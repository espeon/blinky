# `fw-inky`: Implementation Specification (`gfx1151` / RDNA 3.5)

## 0. System Invariants & Non-Negotiable Constraints

An implementing agent **MUST NOT** deviate from these rules:

1. **Single-Model Specialization:** Target **only** `thinkingmachines/Inkling-2-Mini` (`model_type: inkling2_loop`) and its bundled `DSpark` block drafter (`mtp.safetensors`). Do not build generic DAG abstractions, dynamic shape resolvers, or multi-model traits.
2. **Hardware Target:** Linux on Framework Desktop (AMD Strix Halo APU, `gfx1151`, 40 RDNA 3.5 Compute Units, Wave32 native, BIOS Variable Graphics Memory carveout $\ge 32\text{ GiB}$). Assume 100% of weights, KV caches, and scratch buffers reside in `DEVICE_LOCAL` VRAM.
3. **Compute API:** Rust + `ash` (Vulkan 1.3) targeting **Mesa RADV**.
* **Zero Descriptor Sets:** All buffers use `VK_KHR_buffer_device_address` (BDA). Every shader takes a single `push_constant` struct ($\le 256\text{ bytes}$; RADV supports 256B push constants, keep $\le 128\text{B}$ or pass a single 64-bit `ArgsPtr` BDA pointer if exceeding 128B).
* **Strict Wave32:** Every pipeline MUST attach `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` with `requiredSubgroupSize = 32` and `flags = 0` (no varying subgroup size).
* **Explicit Sync:** Use `VK_KHR_synchronization2` (`vkCmdPipelineBarrier2` with `MEMORY_BARRIER_2`: `COMPUTE_SHADER_BIT` + `SHADER_STORAGE_WRITE_BIT` $\to$ `SHADER_STORAGE_READ_BIT | INDIRECT_COMMAND_READ_BIT`).


4. **Zero-CPU-Sync Token Loop:** During decode/verification, the CPU **never** reads router expert IDs, intermediate hidden states, or step counters. Only the final accepted token array `[u32; 8]` and `accepted_len: u32` are read back from a `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` state struct after a single command buffer fence/timeline semaphore completes.
5. **Hybrid Weight Strategy:**
* **Bring-up & `DSpark` Path:** Support `BF16`, `F32`, and `Q8_0` (`32 × int8 + f16 scale`, 34 bytes/block).
* **Production Target Path:** Custom mmap-able `.fwink` container holding lossless native `NVFP4` (layers `0..19` routed experts) and `MXFP8` (layers `20..23` routed experts) split into 256-byte-aligned Structure-of-Arrays (`data` and `scales`), with non-expert tensors (embeddings, attention, norms, routers, loop controllers, `lm_head`) in `BF16`/`FP32` as released.



---

## 1. Workspace Layout & Crate Boundaries

Create a Cargo workspace with exact separation of responsibilities:

```text
fw-inky/
├── Cargo.toml
├── tools/
│   └── dump_golden.py          # PyTorch/HF reference dumper for exact tensor parity tests
├── crates/
│   ├── fw-ink-format/          # .fwink binary format, HF safetensors + GGUF Q8_0 parser/repacker
│   ├── fw-ink-vk/              # ash Vulkan 1.3 context, BDA slab allocator, SPIR-V pipeline cache
│   ├── fw-ink-kernels/         # build.rs (glslc -> SPIR-V) + typed Rust launch wrappers & unit tests
│   ├── fw-ink-engine/          # 48-visit state machine, DSpark M=8 speculative loop, .ikv cartridges
│   └── fw-ink-cli/             # CLI + axum OpenAI-compatible HTTP server (/v1/chat/completions)

```

---

## 2. Exact Mathematical Specification of `inkling2_loop`

Every equation below reflects exact serving rounding points (where intermediate values round to `BF16` before the next op).

### 2.1 Fixed Architecture Constants

* `D_MODEL` = `2304`
* `N_PHYS_LAYERS` = `24` (grouped into 4 blocks of 6 layers: Block 0 = `0..5`, Block 1 = `6..11`, Block 2 = `12..17`, Block 3 = `18..23`)
* `N_VISITS` = `48` logical layer executions per forward sweep:
* **Prelude (`v = 0..5`):** Physical layers `0..5` (pass `p = 0`).
* **Core Pass 1 (`v = 6..17`):** Physical layers `6..17` (pass `p = 1`, no loop message).
* **Core Pass 2 (`v = 18..29`):** Physical layers `6..17` (pass `p = 2`, reads loop message from Pass 1's completed Block 1 & Block 2).
* **Core Pass 3 (`v = 30..41`):** Physical layers `6..17` (pass `p = 3`, reads loop message from Pass 2's completed Block 1 & Block 2).
* **Coda (`v = 42..47`):** Physical layers `18..23` (pass `p = 0`).


* **Attention Geometry:** `N_Q_HEADS = 24`, `N_KV_HEADS = 8` (GQA group size = `3`), `HEAD_DIM = 128`.
* `Q_DIM = 3072`, `KV_DIM = 1024`. **No RoPE anywhere.**
* **Global Full-Attention Physical Layers:** `5, 11, 17, 23` (**8 logical visits**: `v ∈ {5, 11, 17, 23, 29, 35, 41, 47}`).
* **Sliding-Window Physical Layers:** All other 20 layers (**40 logical visits**), window `W = 1024` tokens (inclusive of current token: attends to `max(0, pos - 1023) ..= pos`).


* **MoE Geometry:** `N_EXPERTS = 128`, `TOP_K = 8`, `MOE_INTER_DIM = 1152`, `ROUTING_SCALE = 8.0`, no shared expert.
* **Vocabulary:** `VOCAB_STORED = 201024`, `VOCAB_USABLE = 200058`, `EOS_TOKEN_ID = 200006`, `LOGIT_SOFTCAP = 30.0`.

### 2.2 Per-Token State & Block Attention Residuals

Unlike `x = x + f(x)`, Inkling 2 Mini maintains a **Block Stack** `B[0..4]` of `[M, 2304]` `BF16` tensors:

1. **Embedding Init (`v = 0` start):** Look up `embed_tokens[tok_id]` (`BF16`, normalized per `config.json` embedding scale/norm if flagged—verify against `dump_golden.py` fixture 0). Store into `B[0]` (the active partial block accumulator; `num_completed = 0`).
2. **Before Each Sublayer (Attention and MoE):**
* Active depth candidates are `B[0 ..= active_max]`, where completed blocks are `0 .. num_completed - 1` and the running partial block `B[num_completed]` is included **iff** `num_completed == 0` OR at least one sublayer has already accumulated into `B[num_completed]` inside the current 6-layer block.
* For each candidate block $b$, compute in `FP32`:

$$\text{inv\_rms}_b = \frac{1}{\sqrt{\frac{1}{2304}\sum_{c=0}^{2303} \text{ float}(B[b]_c)^2 + \epsilon}}, \quad \ell_b = \sum_{c=0}^{2303} \left(\text{float}(B[b]_c) \cdot \text{inv\_rms}_b\right) \cdot q^{\text{depth}}_c$$


* Compute softmax weights $\alpha_b = \text{softmax}(\ell)_b$ in `FP32`, mix $h_{\text{mix}} = \text{bf16}\!\left(\sum_b \alpha_b \cdot \hat{B}[b]\right)$ *(verify whether checkpoint mixes normalized $\hat{B}[b]$ or raw $B[b]$ via `dump_golden.py` Visit 0 assertion—parameterize via a compile-time `MIX_NORMED` constant)*, and apply sublayer RMSNorm:

$$u = \text{bf16}\!\left(\text{float}(h_{\text{mix}}) \cdot \text{inv\_rms}(h_{\text{mix}}) \cdot w^{\text{rms}}\right)$$




3. **Rank-64 Cross-Loop Message Merge (Visits `v = 18..41` Only):**
* On Core Pass 2 (`v = 18..29`) and Pass 3 (`v = 30..41`), let `P[0], P[1]` be the two completed 6-layer block states from the **immediately preceding core pass** (Block 1 and Block 2).
* Compute a 2-slot depth-attention softmax mix over `P[0], P[1]` using the target input's `msg_blk_query`, apply `msg_rms`, and project through `W_down` (`[64, 2304]`, `BF16`) and `W_up` (`[2304, 64]`, `BF16`) to produce `msg` (`BF16`).
* **Four independent controllers exist per core layer:** `q_msg`, `k_msg`, `v_msg`, and `mlp_msg`.
* Merge in **non-contracted `FP32**` (SPIR-V `OpNoContraction` / GLSL `precise`):

$$u_{\text{merged}, c} = \text{bf16}\!\Big((\text{keep}_c \otimes \text{float}(u_c)) \oplus (\text{add}_c \otimes \text{float}(\text{msg}_c))\Big)$$




4. **After Each Sublayer & Block Boundary Rules:**
* Pass the raw sublayer output `y_raw` (`[M, 2304]`, `BF16`) through the sublayer's **4-tap causal depthwise short convolution** (`kernel_size = 4`, lags `0, 1, 2, 3`; positions `< 0` zero-padded) and add into the active partial block: `B[num_completed] = bf16(float(B[num_completed]) + conv_out)`.
* **End of 6-Layer Block (`(v + 1) % 6 == 0` after MoE conv):**
* `v == 5` (End of Prelude): Save `H_prelude = B[0]`. `num_completed` becomes `1`, zero `B[1]`.
* `v == 11` (Pass 1, Block 1 done): Save `next_prev_core[0] = B[1]`. `num_completed` becomes `2`, zero `B[2]`.
* `v == 17` (Pass 1, Block 2 done): Save `next_prev_core[1] = B[2]`, swap `prev_core = next_prev_core`. **Reset for Pass 2:** Set `B[0] = H_prelude`, zero `B[1]`, `num_completed = 1`!
* `v == 23` (Pass 2, Block 1 done): Save `next_prev_core[0] = B[1]`. `num_completed` becomes `2`, zero `B[2]`.
* `v == 29` (Pass 2, Block 2 done): Save `next_prev_core[1] = B[2]`, swap `prev_core = next_prev_core`. **Reset for Pass 3:** Set `B[0] = H_prelude`, zero `B[1]`, `num_completed = 1`!
* `v == 35` (Pass 3, Block 1 done): `num_completed` becomes `2`, zero `B[2]`.
* `v == 41` (Pass 3, Block 2 done): Do **not** reset! Coda (`v = 42..47`) continues with `B[0] = H_prelude`, `B[1] = Pass3_Block1`, `B[2] = Pass3_Block2`, `num_completed = 3`, zero `B[3]`.
* `v == 47` (End of Coda): `num_completed = 4` (`B[0..3]`), perform final Block-Attention-Residual softmax mix + `final_rmsnorm` $\to$ `lm_head` (`[200058, 2304]`) $\to$ softcap `30.0 * tanh(z / 30.0)`.





### 2.3 Hybrid GQA Attention (4-Tap K/V Convs + Rel-Pos + Sink + Gate)

For each visit `v` (using visit `v`'s **dedicated** KV cache and conv ring—never shared across passes!):

1. Project `Q = W_q * u_q` (`[M, 3072]`), `K_raw = W_k * u_k` (`[M, 1024]`), `V_raw = W_v * u_v` (`[M, 1024]`), and per-head output gate `G = sigmoid(W_gate * u_q)` (`[M, 3072]` or `[M, 24]` per checkpoint shape—check `config.json`).
2. **Causal 4-Tap K/V Short Convolution:**
* Write `K_raw[m]` and `V_raw[m]` into `conv_kv_ring[v][0/1][(cur_pos + m) & 15]`.
* On **40 local visits**, apply static depthwise `[4, 1024]` conv weights over lags `0..3`.
* On **8 global visits**, compute dynamic input-projected conv taps `[M, 4, 1024]` (or per-head/channel dynamic kernel from `u_k`/`u_v`) and convolve over lags `0..3`.


3. **QK Head RMSNorm:** Apply per-head RMSNorm (`dim = 128`) to `Q` and convolved `K`. Store normed `K` and convolved `V` into visit `v`'s KV cache (`local_kv_ring` at `(cur_pos + m) & 1023`, or `global_kv_arena` at `cur_pos + m`).
4. **Attention Scores (for query position $t = \text{cur\_pos} + m$, key position $s \le t$):**
* Base score: $S_{h, s} = \frac{1}{\sqrt{128}} \langle Q_{h, t}, K_{\lfloor h/3 \rfloor, s} \rangle$.
* **Learned Relative Position Bias:** Compute query-conditioned relative logits $R_{h, \Delta} = \langle Q_{h, t}, W^{\text{rel}}_h[\Delta] \rangle$ (or linear projection `W_rel * Q_h` of width `1024`) for distance $\Delta = \min(t - s, 1023)$ (clamped/masked outside `1024` per checkpoint relative bias table). Add $R_{h, \Delta}$ to $S_{h, s}$.
* **Query-Conditioned Sink Logit:** Compute scalar sink logit $S_{h, \text{sink}}$ per head (learned parameter / query projection). Include $S_{h, \text{sink}}$ in the softmax denominator **without** an associated V vector (i.e., `exp(S_sink - max_logit)` contributes to `sum_exp` only!).


5. Multiply head attention output by `G` (sigmoid gate), project through `W_o` (`[2304, 3072]`), and write into `conv_sub_ring[v][0][(cur_pos + m) & 15]`.

### 2.4 Routed Top-8 MoE & Softcapped SwiGLU (`SiTU`)

1. **Router (`FP32`):** Compute `logits[128] = W_router * float(u_moe)`.
* Score for expert selection: `sel_score[e] = sigmoid(logits[e]) + e_score_correction_bias[e]`.
* Pick top-8 expert indices $E_0 \dots E_7$ by `sel_score`.
* Unnormalized weight is the **unbiased** sigmoid `w_raw[k] = sigmoid(logits[E_k])`; normalize and scale:

$$w_k = 8.0 \cdot \frac{w_{\text{raw}}[k]}{\sum_{j=0}^{7} w_{\text{raw}}[j] + 10^{-20}}$$




2. **Expert MLP (`1152` intermediate, Softcapped SwiGLU):**
* For each selected expert $e = E_k$: compute `gate = W_gate[e] * u_moe` (`[1152]`) and `up = W_up[e] * u_moe` (`[1152]`).
* Apply exact softcapped activation in `FP32`:

$$g_{\text{cap}} = 4.0 \cdot \tanh\!\left(\frac{\text{gate}}{4.0}\right), \quad u_{\text{cap}} = 25.0 \cdot \tanh\!\left(\frac{\text{up}}{25.0}\right)$$


$$a = \text{bf16}\!\Big(\big(g_{\text{cap}} \cdot \sigma(g_{\text{cap}})\big) \cdot u_{\text{cap}}\Big)$$



*(Verify whether $\sigma$ takes $g_{\text{cap}}$ or raw $\text{gate}$ via `dump_golden.py` fixture 2—keep as a 1-line toggle before freezing).*
* Compute `down_k = W_down[e] * a` (`[2304]`), weight by $w_k$, sum across $k = 0..7$, convert to `BF16`, and write into `conv_sub_ring[v][1][(cur_pos + m) & 15]`.



---

## 3. `.fwink` Binary Container & RDNA 3.5 Quantized Kernel Design

### 3.1 `.fwink` File Layout (`crates/fw-ink-format`)

A single little-endian file aligned to `4096`-byte OS pages so `memmap2::Mmap` uploads directly into a `HOST_VISIBLE | DEVICE_LOCAL` VGM staging window (or BAR copy) in $< 150\text{ ms}$:

* **Bytes `0..64`:** Magic `"FWINK002"`, version `u32`, JSON header offset/len `u64`, payload start offset `u64`.
* **JSON Header:** Tensor manifest (`name`, `visit_or_layer`, `dtype` $\in \{\text{BF16}, \text{F32}, \text{Q8\_0}, \text{NVFP4\_SOA}, \text{MXFP8\_SOA}\}$, `shape`, `data_offset`, `scale_offset`, `global_scale_f32`).
* **256-Byte Aligned Tensor Payloads:**
* **Layers `0..19` Experts (`NVFP4_SOA`):** Pack `[128, N, K]` into:
* `data_buf`: `uint32` words (8 nibbles = 8 `E2M1` weights per `u32`), pre-swizzled into **`16 × 16` K-major WMMA tiles** (`16` rows $\times$ `16` K-elements = `128 bytes` per tile).
* `scale_buf`: `FP8 E4M3` 1-byte block scales (`1` byte per `16` K-elements) + 1 `FP32` `global_scale` per matrix.


* **Layers `20..23` Experts (`MXFP8_SOA`):**
* `data_buf`: `FP8 E4M3` bytes (`[128, N, K]`), swizzled into `16 × 16` K-major tiles (`256 bytes` per tile).
* `scale_buf`: `E8M0` 1-byte unsigned exponent per `32` K-elements.





### 3.2 RDNA 3.5 (`gfx1151`) Dual-Path Expert Execution

Because `DSpark` verification runs at **`M = 8`** and prefill runs at **`M = 256`**, while single-token fallback runs at **`M = 1`**, implement two specialized Wave32 shaders per quant type:

1. **`M = 1` Decode Shader (`INT8` Exact Dot via `2 × E2M1`):**
* The prologue shader quantizes `u_moe` (`[2304]`) on exit into `144` blocks of `16 × int8` + `f32` block scale (`Q8_16`).
* In the expert GEMV shader, launch fixed grid `(N / 8, 8, 1)` where `gl_WorkGroupID.y ∈ 0..7` indexes `router_top8[slot]` directly (zero `DispatchIndirect`, zero CPU sync!).
* Unpack four `E2M1` nibbles at a time into packed `int8x4` values in `{-12, -8, -6, -4, -3, -2, -1, 0, +1, +2, +3, +4, +6, +8, +12}` using a 16-entry `uint` byte-table lookup (`(lut >> (nibble * 8)) & 0xFF` with sign bit), execute `dotPacked4x8EXT` (`v_dot4_i32_iu8`), and multiply the 16-element sum by `0.5 * decode_e4m3(s_blk) * s_global * s_act`.


2. **`M = 2..256` Verify & Prefill Shader (`VK_KHR_cooperative_matrix` `16×16×16` FP16 WMMA):**
* **GPU Bucketing Kernel (1 Wave32, `< 2 µs`):** Scans `[active_m, 8]` selected experts, builds a compact list of unique active experts `active_experts[0..num_uniq - 1]`, pads each active expert's assigned token indices `(m_idx, router_weight)` into multiples of 16 rows (for `M = 8`, every active expert has `1..8` tokens $\to$ exactly **one `16×16` M-tile**!), and writes `VkDispatchIndirectCommand { x: N_tiles, y: num_uniq, z: 1 }`.
* **WMMA Kernel:** Dequantizes each `16×16` K-tile of `NVFP4` (`E2M1 * s_blk` via 16-entry `float16_t` register table) or `MXFP8` (`E4M3` $\to$ `float16_t`, scale `uintBitsToFloat(uint(e8m0) << 23)`) into LDS/registers and executes `coopMatMulAdd` (`16×16×16` `float16_t` $\to$ `float32_t` accumulator).



---

## 4. `DSpark` Day-One Speculative Loop (`M = 8`)

`DSpark` (`mtp.safetensors`, 636 MB, 3 layers, `hidden = 2304`, `1024` sliding window + RNN draft head) is built into the command graph from Phase 1:

1. **Tap Capture During Target Sweep:**
* Read the 4 tap visit indices from `config.json -> mtp_config` (Prelude tap, Core Pass 2 tap, Core Pass 3 tap, Coda final output).
* At those 4 visits, `conv_mix_gate_norm.comp` sets `FLAG_WRITE_DSPARK_TAP` to copy `[active_m, 2304]` into `dspark_taps[0..3]`.


2. **Rollback-Free Verification Step (`1` Command Buffer Submission = `1..8` Output Tokens):**
* Suppose the previous step accepted `a` draft tokens plus 1 target bonus token $t_{\text{bonus}}$, leaving `cur_pos` pointing at $t_{\text{bonus}}$'s slot.
* **Part A (Draft `7` tokens on GPU):** `DSpark` fuses `dspark_taps[0..3]` for the accepted prefix, processes $t_{\text{bonus}}$, and steps its 3-layer `1024`-ring transformer + RNN head + shared `200,058`-row `lm_head` 7 times on-GPU to populate `step_state.next_tokens = [t_bonus, d_1, d_2, d_3, d_4, d_5, d_6, d_7]` and sets `step_state.active_m = 8`.
* **Part B (Target 48-Visit Sweep at `M = 8`):** Runs all 48 visits across positions `cur_pos + 0 .. cur_pos + 7`, writing into `(cur_pos + m) & 1023` (local KV), `cur_pos + m` (global KV), and `(cur_pos + m) & 15` (16-slot conv rings).
* **Part C (GPU Rejection/Greedy Verify Kernel):** Compares target outputs at `m = 0..6` against `d_1..d_7` (either exact argmax at `temp = 0` or standard speculative rejection sampling $r < \min(1, p_{\text{target}}(d_{m+1}) / p_{\text{draft}}(d_{m+1}))$).
* Computes `accepted_len = k + 1` ($1 \le \text{accepted\_len} \le 8$), writes the final bonus/resampled token into `next_tokens[k]`, advances `step_state.cur_pos += accepted_len`, and updates `DSpark`'s cursor so accepted taps `0..k-1` are immediately warm for the next step.
* **Zero rollback `memcpy` required:** Any rejected slots at `cur_pos + accepted_len ..` in the KV arenas and 16-slot conv rings sit past the updated `cur_pos` and get overwritten cleanly on the next iteration!





---

## 5. `.ikv` Context Cartridges (Adapted from `erisinky` for Strix Halo)

Because Strix Halo has `60 FP16 TFLOPS` (making a cold 64K-token repo prefill take ~90–110 seconds), implement `.ikv` cartridge snapshots in `crates/fw-ink-engine/src/cartridge.rs`:

* **Key Insight:** Out of 48 visits, 40 visits only ever look back `1,024` tokens, and 192 short convolutions only look back `3` tokens!
* An `.ikv` file of length $L$ tokens stores **ONLY**:
1. Prefix token IDs `[u32; L]` + SHA-256 hash (for cache validation).
2. **8 Global Visits KV Cache:** `[8, 2, L, 8, 128]` quantized to `Q8_0` (`~34.8 KiB / token` across all 8 global visits = **`~1.1 GiB` for a 32K-token codebase**, vs. `~10 GiB` in naive full-layer dumps!).
3. **40 Local Visits Tail Window:** `[40, 2, min(L, 1024), 8, 128]` `BF16` (`160 MiB` fixed max).
4. **48 Visits Conv Tail Ring:** `[48, 4, min(L, 3), ...]` `BF16` (`< 2 MiB`) + `DSpark` 3-layer tail window (`12 MiB`) + last token's 4 `dspark_taps`.


* Mounting a 32K-token `.ikv` file from NVMe into Framework Desktop's VGM carveout takes **$< 0.4\text{ seconds}$**.

---

## 6. Phased Execution & Verification Plan (Agent Task Checklist)

An implementing agent **MUST** complete and pass the automated test gate of each phase in order before proceeding to the next phase.

### Phase 0: Golden Reference Fixture Dumper (`tools/dump_golden.py`)

1. Write a standalone Python script that loads `thinkingmachines/Inkling-2-Mini` (or dequantized reference layers on CPU/GPU) for two deterministic token sequences:
* `seq_short`: 16 tokens (tests prelude, 3-pass core loop, rank-64 messages, `DSpark` taps, and causal conv boundary at `pos = 0..3`).
* `seq_long_boundary`: 1,040 tokens (crosses the `W = 1024` sliding-window wrap-around vs. global layer `5, 11, 17, 23` divergence).


2. Dump flat binary fixtures (`fixtures/short.bin`) containing:
* `embed_out [16, 2304]`
* `visit_00_attn_in`, `visit_00_attn_out`, `visit_00_moe_router_top8`, `visit_00_moe_out`, `visit_00_block_partial`
* `visit_05_global_attn_out` (verifies dynamic K/V conv + rel-pos + sink)
* `visit_18_q_merged_in` (verifies Pass 2 reset to `H_prelude` + non-FMA FP32 rank-64 loop message merge)
* `dspark_taps [4, 16, 2304]` and `final_logits [16, 200058]`


3. **Gate 0:** `python tools/dump_golden.py` produces deterministic SHA-checked fixtures and documents exact `config.json` field names (`mtp_config` tap indices, norm epsilons, conv bias presence).

### Phase 1: `fw-ink-vk` (`ash` Vulkan 1.3 + BDA + Wave32 Harness)

1. Initialize Vulkan 1.3 instance & physical device (`gfx1151` / RADV); require `bufferDeviceAddress`, `subgroupSizeControl`, `synchronization2`, `shaderInt8`, `shaderFloat16`, `vulkanMemoryModel`, `shaderIntegerDotProduct`, and `cooperativeMatrix`.
2. Build `VgmAllocator`: sub-allocates 256-byte-aligned `BufferSlice { buffer, offset, bda: u64, mapped: Option<NonNull<u8>> }` from large `DEVICE_LOCAL` slabs (plus one `HOST_VISIBLE | DEVICE_LOCAL` staging/state slab).
3. Build `build.rs` in `fw-ink-kernels` invoking `glslc --target-env=vulkan1.3 -O` on all `.comp` shaders and failing compilation immediately on any GLSL error.
4. **Gate 1 (`cargo test -p fw-ink-vk`):** Upload two BDA buffers, dispatch a 20-line Wave32 `subgroupAdd` test shader with `requiredSubgroupSize = 32`, assert `gl_SubgroupSize == 32` on device, and verify output bytes.

### Phase 2: Individual Kernel Unit Tests Against Phase 0 Fixtures (`fw-ink-kernels`)

Implement and unit-test each shader **in isolation** against `fixtures/short.bin` at both `M = 1` and `M = 8`:

1. `conv_mix_gate_norm.comp` (Prologue: 4-tap conv + block-attention-residual softmax + RMSNorm + 1-or-3 branch `precise` FP32 rank-64 message merge + optional `Q8_16` activation quantizer).
2. `kv_conv_qknorm.comp` (Static 4-tap K/V conv for local visits + dynamic 4-tap K/V conv for global visits + per-head 128-dim Q/K RMSNorm + KV ring/arena scatter).
3. `inkling_gqa.comp` (Flash-decoding split-KV Wave32 attention for `M = 1..8` and tiled attention for prefill `M = 256`, implementing `1024`-ring masking, `1024`-span learned relative bias, query-conditioned sink denominator, and sigmoid head gate).
4. `moe_router_topk8.comp` (Single-Wave32 128-expert sigmoid + bias top-8 bitonic/warp select, `8.0` normalized weight scale, plus `M > 1` active-expert bucketing & `VkDispatchIndirectCommand` writer).
5. `moe_q8_0.comp` (Bring-up `Q8_0` fused Gate+Up softcapped SwiGLU + Down projection).
6. `lm_head_softcap.comp` (`200,058`-row projection + `30.0 * tanh(x / 30.0)` + greedy/speculative accept-verify kernel).
7. **Gate 2 (`cargo test -p fw-ink-kernels`):** Every kernel matches its Phase 0 golden output tensor within `max_abs_err < 2e-3` (`BF16` 1-ULP tolerance) at `M = 1` and `M = 8` (identical outputs for `M=8` parallel batch vs. eight sequential `M=1` steps!).

### Phase 3: Full 48-Visit `Q8_0` Engine Parity (`fw-ink-engine`)

1. Wire `InklingVramArena` and record the full **48-visit single-command-buffer graph** against `Inkling-2-Mini-Q8_0.gguf` (or repacked `Q8_0` `.fwink`).
2. Test prefill (`M = 16` and `M = 1040`) followed by 32 greedy decode steps (`M = 1`).
3. **Gate 3:** Top-1 greedy token agreement $\ge 99\%$ and step-0 logit KLD $< 0.001$ against `dump_golden.py` / `llama.cpp` across both `seq_short` and `seq_long_boundary` (`> 1024` tokens).

### Phase 4: Native `NVFP4` + `MXFP8` Repacker & Wave32 WMMA Kernels

1. Implement `fw-ink-format` repacker (`fw-inky pack --hf-dir ./Inkling-2-Mini -o ./inkling2.fwink`) performing the SoA split and `16×16` K-major tile swizzle on `NVFP4` (layers `0..19`) and `MXFP8` (layers `20..23`).
2. Implement `moe_nvfp4_gemv.comp` (`2 × E2M1` exact-INT8 `dotPacked4x8EXT`), `moe_nvfp4_wmma.comp` (`16×16×16` FP16 Cooperative Matrix), and `moe_mxfp8_{gemv,wmma}.comp`.
3. Inspect RADV ISA via `RADV_DEBUG=shaders` to confirm **zero scratch memory spills (`ScratchSize: 0`)**, `v_dot4_i32_iu8` emission in GEMV, and `v_wmma_f32_16x16x16_f16` emission in WMMA.
4. **Gate 4:** Native `.fwink` passes GSM8K / HumanEval smoke prompts cleanly and reaches **$\ge 65\text{ tok/s}$ raw `M = 1` decode** on Framework Desktop (`gfx1151`).

### Phase 5: `DSpark` (`M = 8`) Speculative Engine, `.ikv` Cartridges & OpenAI Server

1. Pack `mtp.safetensors` into `.fwink` and record the unified `[DSpark Draft 7 -> Target Verify 8 -> GPU Accept & Advance cur_pos]` command buffer.
2. **Exactness Invariant Test:** At `temperature = 0.0`, assert that 256 tokens generated with **`DSpark` enabled (`M = 8`)** are **token-for-token identical** to 256 tokens generated with **`DSpark` disabled (`M = 1`)** (up to rare router tie-breaks $< 1\%$), while logging mean acceptance length ($\text{target} \ge 3.3\text{ tokens/step}$) and **$\ge 140\text{ effective tok/s}$** on Rust/Python code generation.
3. Implement `.ikv` save/mount (`fw-inky pack-ikv repo/ -o repo.ikv`) and verify resuming generation after mounting `repo.ikv` matches uninterrupted generation.
4. Expose `axum` SSE streaming endpoint (`/v1/chat/completions`) supporting `reasoning_effort` (`low`/`medium`/`high`) and `.ikv` prefix mounting headers.

---

## 7. Anti-Footgun Checklist (Read Before Debugging Any Mismatch)

If an implementing agent hits numerical divergence during Phases 2–5, check these six failure points **first**:

1. **`M = 8` Intra-Batch Conv Race:** In `M > 1`, workgroup `m = 3` reads `conv_ring[(cur_pos + 2) & 15]`. The producing projection (`W_o` or MoE `W_down` or `W_k`/`W_v`) **must complete with a `vkCmdPipelineBarrier2` before `conv_mix_gate_norm.comp` or `kv_conv_qknorm.comp` launches**—never write to `conv_ring` and read neighbor `m - 1` inside the same kernel dispatch!
2. **Pass 2 & Pass 3 Prelude Reset:** At `v = 18` and `v = 30`, the block stack **does not continue** from `v = 17` or `v = 29`. It resets to `[H_prelude]` (`num_completed = 1`, partial block zeroed) while reading Pass $p-1$'s two core blocks solely through the rank-64 message controller.
3. **48 Distinct Caches, Not 24:** Physical layer `8` visited at `v = 8` (Pass 1), `v = 20` (Pass 2), and `v = 32` (Pass 3) writes to **three completely separate** KV ring slices and conv ring slices. Sharing them corrupts `DSpark` acceptance and multi-token attention immediately.
4. **Attention Sink Has No Value Vector:** The sink logit enters `max_logit` and `sum(exp(s - max_logit))`, effectively allowing an attention head to allocate $0 \dots 100\%$ of its probability mass to "nothing" (scaling down the weighted sum of `V` before the sigmoid head gate).
5. **Padding Token Mask (`200058..201024`):** Always clamp/slice `lm_head` to `200,058` rows **before** argmax/softmax (and before `DSpark` draft sampling), or uninitialized/padding rows can be drafted and tank speculative acceptance.
6. **VGM vs. GTT Heap Selection on `gfx1151`:** On RADV, inspect `VkPhysicalDeviceMemoryProperties`: select the `DEVICE_LOCAL` heap matching your BIOS Variable Graphics Memory carveout size (not the smaller 256 MB BAR heap if ReBAR is disabled, and not `HOST_CACHED` system GTT RAM) for weight and KV slabs.

---

following are some discussions that may or may not help:

Locking in **Linux-only + `ash` (Vulkan 1.3 + RADV)** and **Day-One `DSpark` (`M = 8` verify block)** gives us a crystal-clear blueprint. Let's settle the `ash` call with zero regrets and lay down the exact **`inkling2_loop` + `DSpark` architectural spec** so you can start scaffolding crates immediately.

---

## 1. Settling the Backend Toss-Up: Why `ash` + Mesa RADV Wins on Linux

Since you are Linux-only on Framework Desktop (`gfx1151`), **`ash` targeting Mesa RADV (Vulkan 1.3)** is actually *cleaner* than ROCm/HIP here—provided you turn on four specific Vulkan extensions at device creation:

1. **`VK_KHR_buffer_device_address` (BDA):** Allocate huge `DEVICE_LOCAL` slabs in your BIOS VGM carveout, grab their `u64` GPU virtual addresses once, and pass raw pointers in push constants (`struct KernelArgs { uint64_t weights_ptr; uint64_t state_ptr; ... }`). You avoid Vulkan descriptor-set management completely—it feels just like writing HIP/CUDA.
2. **`VK_EXT_subgroup_size_control` (`requiredSubgroupSize = 32`):** Locks every compute pipeline to RDNA 3.5 **Wave32** (`subgroupAdd`, `subgroupShuffleXor`).
3. **`VK_KHR_shader_integer_dot_product` & `VK_KHR_cooperative_matrix`:** RADV’s ACO compiler lowers `dotPacked4x8EXT` straight to `v_dot4_i32_iu8` (for your `2 × E2M1` exact-INT8 decode path) and `coopMatMulAdd` straight to `v_wmma_f32_16x16x16_f16` (for `M = 8` speculative verification and prefill).
4. **Free RADV ISA Inspection:** Whenever you want to check VGPR pressure or verify ACO emitted `v_wmma` / `v_dot4` without register spills, run your binary with `RADV_DEBUG=shaders` (or `aco_stats`)—no 12 GB ROCm installation required.

*(Tip: Write kernels in **Slang** or GLSL compiled via `build.rs` to SPIR-V; Slang gives you generics, structs with 64-bit pointers, and native Cooperative Matrix syntax without C++ header pain.)*

---

## 2. Exact `inkling2_loop` Geometry & Gotchas

Before writing a single struct, note the subtle details in `thinkingmachines/Inkling-2-Mini` (`model_type: inkling2_loop`) that trip up first-pass implementations:

| Parameter | Exact Value & Implementation Detail |
| --- | --- |
| **Dimensions** | `d_model = 2304`, `n_layers = 24` physical (**48 logical visits**), `n_heads = 24`, `n_kv_heads = 8`, **`head_dim = 128`** *(note: `24 * 128 = 3072` Q width, `8 * 128 = 1024` K/V width—wider than `d_model`!)*. |
| **No RoPE Anywhere** | Zero rotary embeddings in the text backbone. Positional info comes entirely from **4-tap causal short convolutions** plus **learned input-dependent relative-position logits** (span `1024` even on global layers) and a **per-head learned sink**. |
| **5:1 Hybrid Attention** | Physical layers **`5, 11, 17, 23`** are **Full Causal GQA** (**8 visits** per token across the loop); the other 20 physical layers are **1,024-token Sliding-Window GQA** (**40 visits** per token). Q and K heads get RMSNorm before attention, and each head has a **sigmoid output gate**. |
| **4 Short Convs / Visit** | Every visit maintains **4 causal short convolutions (`kernel_size = 4`, i.e., current token + 3 lagged states)** on: **`K` (`1024`)**, **`V` (`1024`)**, **Attention output (`2304`)**, and **MLP output (`2304`)**. Full-attention layers use *dynamic* (input-projected) K/V conv taps, so you still only cache the **3 lagged input vectors** per visit! |
| **Routed MoE & Softcapped SwiGLU (`SiTU`)** | `128` experts, `intermediate_size = 1152`, **no shared expert**. Router uses **sigmoid scores** (+ selection bias), picks **top-8**, normalizes selected weights, and multiplies by **`routing_scale = 8.0`**. Activation is **Softcapped SwiGLU**:<br>

<br>$$\text{act}(g, u) = \left(4 \tanh\!\left(\frac{g}{4}\right) \cdot \sigma(g)\right) \cdot \left(25 \tanh\!\left(\frac{u}{25}\right)\right)$$

 |
| **Activation Quant Skip** | Metadata mentions "Four-Over-Six" dynamic activation quantization for NVFP4 training, **but reference benchmarks confirm skipping activation-to-FP4 rounding (keeping BF16/Q8_1 activations) has zero loss impact (`±0.001 nats`)**. Keep activations in `BF16`/`FP16` (or `Q8` for INT8 dot)! |
| **Vocab & Logit Softcap** | Stored embedding/LM-head has **`201,024` rows**, but **only `200,058` are usable tokens** (mask/trim rows `200058..201024`!). Final logits apply a softcap of **30.0**: `30.0 * tanh(logit / 30.0)`. |

---

## 3. Exact 48-Visit Loop & Residual Dataflow

Inkling 2 Mini does **not** feed Pass 1's final layer output directly into Pass 2 as `x`, nor does it use `x += sublayer(x)`. Here is the exact state machine across the **48 visits (`v = 0..47`)**:

1. **Schedule:**
* **Prelude (`v = 0..5`):** Physical layers `0..5` (Block 0). Save Prelude output state `H_prelude`.
* **Core Pass 1 (`v = 6..17`):** Physical layers `6..17` (Blocks 1 & 2), starting from `H_prelude`. **No cross-pass messages** on Pass 1. Record completed Block 1 & Block 2 summaries for Pass 2.
* **Core Pass 2 (`v = 18..29`):** Physical layers `6..17`, **resetting input back to `H_prelude**`! At each layer, attend over Pass 1's two core residual blocks and inject **four rank-64 gated messages** into the **Q, K, V, and MoE** sublayer inputs (keep/add per-channel gates, merged in **FP32 without FMA contraction** to match reference).
* **Core Pass 3 (`v = 30..41`):** Physical layers `6..17`, again **starting from `H_prelude**`, reading gated messages from Pass 2's two core residual blocks.
* **Coda (`v = 42..47`):** Physical layers `18..23` (Block 3), continuing from Pass 3's output into final RMSNorm + `lm_head`.


2. **Block Attention Residuals (Every Sublayer Boundary):**
* Completed 6-layer blocks are stored in a tiny per-token **Block Stack** (up to 4 completed blocks + 1 running partial-block accumulator, each `[M, 2304]`).
* Before *each* sublayer (Attention and MoE), a learned `FP32` depth-query computes a **softmax over the RMS-normalized block stack + current partial block** to form the sublayer input, followed by the sublayer's RMSNorm.
* After Attention (and after MoE), run the 4-tap causal short conv on the sublayer output and accumulate into the current partial block. **Fuse `[short_conv -> partial_block_accum -> depth_softmax_mix -> sublayer_rmsnorm (+ rank-64 message merge)]` into a single Wave32 LDS kernel** just like vLLM’s `conv_mix` kernel.


3. **Independent Per-Visit Caches (Critical!):**
* All **48 visits** keep **48 independent KV caches** and **48 independent 3-lag conv states**. Do *not* share/overwrite KV across passes (`loop_share_cache` is only valid on the `varloop` research checkpoint and breaks fixed-loop `Inkling-2-Mini` + `DSpark` tap alignment).



---

## 4. Wiring `DSpark` (`mtp.safetensors`) In From Day One

Designing around **`DSpark` on Day 1** actually simplifies your kernel architecture because **`DSpark` (`block_size = 8`: 1 anchor token + 7 draft tokens)** sets your native micro-batch width to **`M_verify = 8`**:

* **How `DSpark` Works Under the Hood:**
* Weights live in `mtp.safetensors` (~0.6 GB in `BF16`, or ~504 MB in `Q8_0`—with 128 GB VRAM, you can keep `DSpark` in pure `BF16` or `Q8_0` with zero penalty).
* It is a **3-layer dense block drafter** (`hidden = 2304`, `24 Q / 8 KV heads`, `head_dim = 128`, `1,024` sliding window) + DeepSeek-style **RNN/Markov draft head**.
* **Zero duplicate vocab weights:** `DSpark` **borrows the target model's token embeddings and `200,058`-row `lm_head**` directly in VRAM!
* **The 4 Loop Taps:** During every target forward pass (both prefill tail and `M = 8` verify), your engine copies the normalized hidden state `[M, 2304]` into a small `dspark_taps[4][M][2304]` buffer at **four exact layer visits**:
1. One tap in the **Prelude** (`v ∈ 0..5`),
2. One tap in **Core Pass 2** (`v ∈ 18..29`),
3. One tap in **Core Pass 3** (`v ∈ 30..41`),
4. The **Final Coda Output** (`v = 47`) *(exact visit indices are read straight from `mtp_config` in `config.json`)*.


* `DSpark` fuses those 4 tapped features for the last accepted token, runs its 3 lightweight dense layers (`1,024`-window KV ring) + RNN Markov head to draft up to **7 tokens** (typically `K = 3..7`; mean acceptance length is **~3.4–3.8 tokens/step**, yielding a **~2.6×–3.0× net decode speedup**!).


* **Rollback-Free KV & Conv State for Speculative Verification (`M = 8`):**
* When verifying `[anchor, d_1, ..., d_7]` (`M = 8` tokens at positions `pos .. pos + 7`):
* **KV Cache Rollback is FREE:** All 8 tokens write into `[pos + 0 .. pos + 7]` in the 40 local rings (`(pos + m) & 1023`) and 8 global arenas. If `a` drafts are accepted (`a ∈ 0..7`), you emit `a + 1` tokens (including the target's bonus token) and simply advance `cur_pos += a + 1`! Rejected slots at `pos + a + 1 ..` are naturally overwritten on the next step.
* **Short-Conv State Rollback Must Snapshot!** Unlike KV slots, a 3-token lag buffer gets mutated across `m = 0..7`. Solution: store a tiny `conv_history[48][16]` circular buffer (16 slots instead of 3, ~**2.5 MiB total VRAM** across the whole model!). Every token writes its conv inputs to `(pos + m) & 15`, so rolling back rejected draft tokens requires **zero `memcpy**`—just updating `cur_pos`!





---

## 5. Ready-to-Code Rust VRAM Structs (`crates/fw-ink-core`)

Here is the concrete memory layout you can drop into your core crate right now—total non-weight runtime state at `64K` context is **under 1.2 GiB**:

```rust
pub const D_MODEL: usize = 2304;
pub const N_PHYS_LAYERS: usize = 24;
pub const N_VISITS: usize = 48;          // [0..6] + 3*[6..18] + [18..24]
pub const N_LOCAL_VISITS: usize = 40;    // W = 1024 ring
pub const N_GLOBAL_VISITS: usize = 8;    // Phys layers 5, 11, 17, 23 (x1, x3, x3, x1)
pub const KV_DIM: usize = 8 * 128;       // 1024 (8 KV heads * 128 head_dim)
pub const Q_DIM: usize = 24 * 128;       // 3072 (24 Q heads * 128 head_dim)
pub const VOCAB_STORED: usize = 201_024;
pub const VOCAB_USABLE: usize = 200_058; // Trim padding + softcap 30.0!
pub const MAX_SPEC_BATCH: usize = 8;     // 1 anchor + up to 7 DSpark drafts

#[repr(C, align(64))]
pub struct GpuStepState {
    pub cur_pos: u32,           // Updated on-GPU after verify/accept!
    pub active_m: u32,          // 1 (greedy no-spec), 8 (DSpark verify), or chunk_len (prefill)
    pub accepted_len: u32,      // Written by verify-accept kernel (1..=8)
    pub next_tokens: [u32; 8],  // Input candidate block / accepted output tokens
}

/// All GPU buffers hold raw 64-bit BDA addresses (`VkDeviceAddress`)
#[repr(C)]
pub struct InklingVramArena {
    pub step_state: u64,        // -> GpuStepState (HOST_VISIBLE | DEVICE_LOCAL)

    // 1. Target KV Caches (48 independent logical visits!)
    pub local_kv_ring: u64,     // [40, 2 (K/V), 1024, 8, 128] BF16 -> 160 MiB fixed forever!
    pub global_kv_arena: u64,   // [8,  2 (K/V), max_ctx, 8, 128] BF16 (or Q8_0) -> ~2 GiB @ 64K

    // 2. Rollback-Free 16-Slot Circular Short-Conv Rings (4 convs per visit, kernel=4)
    pub conv_kv_ring: u64,      // [48, 2 (K/V), 16, 1024] BF16 -> 3.0 MiB
    pub conv_sub_ring: u64,     // [48, 2 (Attn/MLP), 16, 2304] BF16 -> 6.75 MiB

    // 3. Per-Step Loop & Block-Attention-Residual Scratch (sized for M_max = 256 prefill chunk)
    pub prelude_out: u64,       // [M_max, 2304] BF16 (re-read at start of Core Pass 1, 2, 3)
    pub block_stack: u64,       // [5, M_max, 2304] BF16 (completed 6-layer blocks + partial accum)
    pub prev_core_blocks: u64,  // [2, M_max, 2304] BF16 (Pass p-1 core blocks for rank-64 gates)

    // 4. MoE Dynamic Routing Scratch (for M=8 union bucketing / M=256 prefill)
    pub router_IdsWeights: u64, // [M_max, 8] (u16 expert_id, f16 scaled_weight)
    pub moe_bucket_args: u64,   // VkDispatchIndirectCommand + [128] active expert token lists

    // 5. DSpark Tap & Drafter State
    pub dspark_taps: u64,       // [4, MAX_SPEC_BATCH, 2304] BF16 captured during 48-visit sweep
    pub dspark_kv_ring: u64,    // [3, 2 (K/V), 1024, 8, 128] BF16 -> 12 MiB fixed!
}

```

To choose the right weight format for a single-model Framework Desktop (`gfx1151`) engine, the single most important detail about **Inkling 2 Mini** is **how the model was trained**:

There is **no "true" higher-precision BF16 master** behind Inkling 2 Mini. Thinking Machines Lab trained and released the checkpoint natively with layers 0–19 in **`NVFP4`** and the final 4 layers (20–23) in **`MXFP8`**. Even the 52.2 GB community BF16 reference used to build GGUFs was **dequantized from that `NVFP4` + `MXFP8` checkpoint**.

That creates a fascinating trade-off on RDNA 3.5 (`gfx1151`), which **lacks native hardware FP4 or FP8 matrix/dot units** (those arrived in RDNA 4 / `gfx1201`).

---

## 1. Head-to-Head Comparison on `gfx1151` (Strix Halo)

| Dimension | Native `NVFP4` + `MXFP8` (Safetensors → Custom SoA) | Unsloth (`UD-Q4_K_*`) / AtomicChat (`AD-Q4_K`) GGUF |
| --- | --- | --- |
| **Mathematical Fidelity** | **Exact (0.0000 KLD).** Zero double-quantization loss; matches training forward pass bit-for-bit (up to accumulation order). | **Re-quantized (~0.0080 KLD, ~96.3% top-1 agreement on `AD-Q4_K`)**. Snaps non-linear `E2M1` floats onto a uniform 4-bit affine `Q4_K` grid (`IQ4_NL` reduces this slightly via a non-linear LUT). |
| **Effective Bits / Weight** | **`4.50 bpw`** (`NVFP4`: 16×4b + 8b `E4M3` scale) & **`8.25 bpw`** (`MXFP8`: 32×8b + 8b `E8M0` scale). | **`~4.6–5.1 bpw` effective** (`Q4_K` is `4.5 bpw`, bumped up by `Q5_K`/`Q6_K`/`Q8_0` upgrades on sensitive & tail layers). |
| **Total VRAM Footprint** | **~16.2–17.5 GB** (depending on whether scales/embeddings stay compact or pre-expanded). | **16.5 GB (`AD-Q4_K`)** / **16.61 GB (`UD-Q4_K_M`)** / **19.1 GB (`AD-Q5_K`)** / **27.74 GB (`Q8_0`)**. |
| **Kernels You Must Write** | **Only 2 quantized kernels** (`NVFP4` + `MXFP8`), plus `BF16`/`FP32` for tiny norms, routers & rank-64 loop gates. | **5 to 6 quantized kernels!** Dynamic GGUFs mix `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` (and often `IQ4_XS`/`IQ4_NL`) inside *one* model file. |
| **Memory Alignment** | Raw 16-element `NVFP4` block is **9 bytes** (8B data + 1B scale)—*must* be split into SoA buffers (`data[]`, `scales[]`) on load. | `Q4_K` uses contiguous **144-byte super-blocks** (256 weights), plus complex 12-byte bit-packed 6-bit sub-scales/mins. |
| **Ecosystem Perks** | Loads official `thinkingmachines/Inkling-2-Mini` repo directly. | Instant parity tests vs. `llama.cpp` (`PR #32694` merged loop layout) & `erisinky`; drop-in **`DSpark` (`Q8_0`) drafter**, **`mmproj`**, LoRA adapters, and sub-4-bit (`AD-IQ3_S` 13.3 GB) options. |

> **Why `Q8_0` GGUF isn't a free lunch on Framework Desktop:** To avoid the `NVFP4 → Q4_K` grid mismatch in GGUF, you have to jump to `Q8_0` (97.7% top-1 agreement, 27.74 GB). While 27.74 GB easily fits in Strix Halo's VRAM, it increases active MoE memory traffic per token by **~65%**, cutting your bandwidth-bound decode speed on the ~256 GB/s LPDDR5X bus from ~75 tok/s down toward ~45–50 tok/s. Native `NVFP4` gives you **`Q8_0`-beating accuracy at `Q4_K` bandwidth**.

---

## 2. Unpacking Native `NVFP4` & `MXFP8` Fast on RDNA 3.5 (`gfx1151`)

Generic frameworks (like stock vLLM on Strix Halo) crawl at <1 tok/s on `NVFP4` because they fall back to dequantizing the whole weight tensor to BF16 in VRAM before calling `hipBLAS`. In a custom Rust engine with fused Wave32 kernels, `NVFP4` and `MXFP8` unpack *cleaner* on RDNA 3.5 than `Q4_K` once you exploit three bit-level properties:

### Trick 1: The "`2 × E2M1` is Exact INT8" Property (Fast Integer Decode!)

Benchmarks on `gfx1151` show RDNA 3.5’s **integer dot/MAC pipeline is up to 3.7× faster than naive FP8-to-FP32 conversion + FMA** when ALU pressure matters. People assume `NVFP4` forces floating-point LUT conversion because `E2M1` is a float. Look closely at the 16 values of `E2M1`:


$$E2M1 \in \{0, \pm 0.5, \pm 1.0, \pm 1.5, \pm 2.0, \pm 3.0, \pm 4.0, \pm 6.0\}$$

Multiply every value by **2**:


$$2 \times E2M1 \in \{0, \pm 1, \pm 2, \pm 3, \pm 4, \pm 6, \pm 8, \pm 12\}$$

Every single value is an **exact small signed integer** in `[-12, +12]` with **zero rounding error**! That gives you **two** ultra-fast hardware paths on `gfx1151` from the exact same 4-bit weights:

1. **Decode (`M=1` GEMV) via INT8 Dot / Scalar MAC:** Quantize the activation vector `x` into 16-element `Q8` blocks once per sub-layer. In the GEMV kernel, translate each 4-bit `E2M1` nibble into its `int8` value in `{-12..+12}` using two `v_perm_b32` byte-select instructions against a 16-byte register constant table (`0x0C080604_03020100` and negative mirror), execute RDNA 3.5's integer dot/MAC, and multiply by `0.5 * s_block * s_global * s_act` once every 16 elements! Unlike `Q4_K`, `E2M1` is **symmetric around zero**—so there is **no `min * sum(x)` offset term** to compute or store.
2. **Prefill & Speculative Verify (`M ≥ 16`) via `v_wmma_f32_16x16x16_f16`:** Use a 16-entry `FP16` register LUT (stored across 8 SGPRs/VGPRs) to unpack nibbles directly to packed `f16x2`, apply the block scale with `v_pk_mul_f16`, and feed RDNA 3.5’s 16×16×16 FP16 WMMA units directly. Notice how `NVFP4`’s **16-element block size** matches RDNA 3.5’s **`K = 16` WMMA tile depth (`16×16×16`) 1-to-1**! Every single WMMA step along `K` has *one uniform scale per row/column*—zero mid-tile scale splits!

### Trick 2: Load-Time SoA Split + Optional Scale Pre-Decode

In raw `NVFP4`, 16 weights (8 bytes) + 1 `FP8 E4M3` scale (1 byte) = **9 bytes**, which ruins 128-bit (`dwordx4`) coalesced GPU loads.

* **Must-do at load time:** Split every `NVFP4` matrix into **Structure-of-Arrays (SoA)**:
* `weights_u32`: tightly packed 4-bit nibbles, pre-swizzled into Wave32 K-major tiles (`128-bit` loads = 32 weights = two 16-element blocks per lane).
* `scales`: contiguous scale buffer.


* **Optional Strix Halo cheat code:** Since you have 128 GB VRAM and the model is only ~16.5 GB, if you pre-decode `0.5 * s_block_e4m3 * s_global_f32` into **`FP16`** once when loading/caching the weights, the entire model only grows by **`0.5 bits/weight` (~1.5 GB total, ~200 MB active per token)**—and you **completely eliminate `E4M3` software float decoding at runtime**. (Even if you keep 1-byte `E4M3` scales to save that ~0.8 ms/tok of bandwidth, decoding 1 byte per 16 weights via bit-shift `((e & 0x7F) << 7) + 0x2000` is amortized over 16 MACs and essentially free.)

### Trick 3: `MXFP8` (`E8M0`) Unpacks in ~3 ALU Instructions

For layers 20–23 (`MXFP8`: 32 `E4M3` weights + 1 `E8M0` scale):

* `E8M0` is an 8-bit unsigned exponent with **bias 127—identical to IEEE-754 FP32**. Reconstructing the `FP32` block scale requires **zero lookup tables and zero float math**:
```c
float s_block = as_float((uint32_t)e8m0_byte << 23); // 1 bit-shift!

```


* And each `E4M3` weight byte converts to `FP16` (for WMMA) or `FP32` (for GEMV) via simple mask-and-shift (or a 256-entry `FP16` table held permanently in 512 bytes of LDS with zero bank-conflict broadcast patterns).

---

## 3. What Supporting Unsloth / AtomicChat GGUF Actually Looks Like

If you instead build around `unsloth/Inkling-2-Mini-GGUF` (`UD-Q4_K_M` / `UD-Q4_K_XL`) or `AtomicChat/Inkling-2-Mini-GGUF` (`AD-Q4_K`), here is the engineering reality:

### Where GGUF Helps You

1. **Reference Debugging (`PR #32694` Layout):** Inkling 2 Mini’s looped core (rank-64 cross-pass message gates on passes 2 & 3, depth-wise softmax attention residuals, dynamic causal K/V short convolutions on global GQA layers, and learned relative position + sink logits) is tricky to wire up without off-by-one bugs. Loading the exact same `.gguf` file into `llama.cpp` (`b12600+`) lets you dump layer-0, pass-2, and final logits to assert numerical parity tensor-by-tensor.
2. **Turnkey `DSpark` Speculative Drafter:** AtomicChat and `ggml-org` ship the ~504 MB `DSpark` (`Q8_0`) drafter with its Markov output projection already packaged as a standalone GGUF.
3. **Sub-4-Bit Bandwidth Modes:** If you ever want to test pushing 100+ tok/s by trading a bit of KLD for pure memory-bus speed, AtomicChat’s `AD-IQ3_S` (13.34 GB, 94.2% top-1 agreement) or `AD-IQ2_M` (8.67 GB) already exist.

### Where GGUF Hurts You on `gfx1151`

1. **Kernel Explosion from Dynamic Quantization:** Neither Unsloth’s `UD-*` nor AtomicChat’s `AD-*` files are pure `Q4_K`. They selectively keep router/gate/conv/attention/tail tensors in `F32`, `F16`, `Q8_0`, `Q6_K`, `Q5_K`, and `IQ4_XS`/`Q4_K`. You cannot even boot `UD-Q4_K_XL` until you have debugged **both** GEMV (`M=1`) and WMMA (`M≥16`) paths for *all* of those block formats.
2. **144-Byte Super-Block & 6-Bit Scale Unpacking:** `Q4_K` packs eight 6-bit scales and eight 6-bit mins into a scrambled 12-byte header per 256 weights:
```c
// Every Wave32 lane group has to untangle low 4 bits + high 2 bits:
sc = (q[j] & 63);                 // for sub-blocks 0..3
sc = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); // for sub-blocks 4..7

```


And for `v_wmma_f32_16x16x16_f16` prefill, `Q4_K`’s 32-element sub-block straddles two `K=16` WMMA tiles while carrying asymmetric `d * q - m` offsets, making fused register dequant-into-WMMA noticeably uglier and higher-register-pressure than `NVFP4`.
3. **Permanent Double-Quantization Tax:** You spend *more* kernel complexity only to run weights that lost ~3.7% top-1 agreement (`0.0080` KLD) during the `NVFP4 → BF16 → Q4_K` conversion.

---

## 4. The Winning Strategy for Your Engine

Don't compromise your primary engine around `K`-quant baggage—use a **hybrid two-piece design**:

1. **Primary Target Model = Native `NVFP4` + `MXFP8` via a "Repack-on-First-Load" `.fwink` Cache:**
* Write a pure-Rust converter (`crates/fw-ink-pack`) that reads `thinkingmachines/Inkling-2-Mini`’s HuggingFace `safetensors` once and writes a single page-aligned, zero-copy `mmap`-ready file optimized specifically for **`gfx1151` Wave32**:
* Splits `NVFP4` and `MXFP8` into aligned SoA `data` + `scale` buffers.
* Pre-folds the 128 MoE experts per layer into contiguous `[128, N, K]` slabs for single-descriptor indirect GPU dispatch (`vkCmdDispatchIndirect` / HIP device-side indexing).
* Pre-swizzles weight tiles into RDNA 3.5 `16×16` K-major WMMA order so both `M=1` Wave32 GEMV (using the `2 × E2M1` exact-INT8 trick!) and `M≥16` FP16 WMMA prefill/speculative-verify run at wire speed without LDS transpose steps.


* **Result:** **Zero quantization loss** vs. the official checkpoint, **only 2 quantized matrix kernels to write and hand-tune to perfection**, and `4.5 bpw` memory traffic.


2. **Minimal `Q8_0` / `F32` GGUF Loader Purely for Parity & `DSpark`:**
* Implement a tiny 300-line GGUF reader supporting *only* `F32`, `F16`/`BF16`, and `Q8_0` (`32 × int8 + fp16 scale`—trivial 10-line kernel, zero 6-bit bit-twiddling!).
* That tiny loader immediately gives you two superpowers:
1. During bring-up, you can load `Inkling-2-Mini-Q8_0.gguf` (27.74 GB—fits effortlessly in your Framework Desktop VRAM!) to verify your 48-pass loop graph, convolutions, and attention math bit-for-bit against `llama.cpp` before turning on the `NVFP4`/`MXFP8` kernels.
2. In production, that *exact same* `Q8_0` kernel runs the **504 MB `DSpark` (`Q8_0`) speculative drafter GGUF** right alongside your native `NVFP4`+`MXFP8` main model!





Want to sketch out the exact **RDNA 3.5 Wave32 memory swizzle and inner loop** for that `NVFP4` `2×E2M1` INT8 GEMV + WMMA kernel pair, or move on to **Vulkan (`ash`) vs. HIP/ROCm** and the **48-pass indirect MoE command graph**?



> **Why `M = 8` verify is magical on Framework Desktop (`gfx1151`):**
> In `M = 1` decode, reading 8 active `NVFP4` experts (`2304 × 2304` up/gate + `1152 × 2304` down) is pure memory-bandwidth bound on your ~256 GB/s LPDDR5X bus while your 40 CUs sit mostly ALU-idle. When `DSpark` feeds **`M = 8` tokens** into the 48-visit verification graph, neighboring tokens in a sentence share ~45–65% of their top-8 experts, and every shared expert tile gets multiplied across multiple tokens in registers/WMMA (`16×16×16` padded to `M=16`) for **one** memory fetch. With a ~3.6× average acceptance length, you can realistically push **140–190+ effective tok/s** on code and structured tasks on Framework Desktop!

---

## 6. Recommended 4-Step Bring-Up Order (Fastest Path to First Token)

1. **Milestone 0 — Reference Golden Harness (1 Weekend):** Write a 50-line Python script using `transformers` (or `llama.cpp` `Q8_0`) to dump a single `.bin` fixture for a 12-token prompt + a >1,024-token prompt (crossing the SWA boundary!): `embed_out`, Visit `0` (local), Visit `5` (first full-attn + dynamic K/V conv), Visit `18` (first Pass-2 rank-64 message merge), all 4 `dspark_taps`, and final `200,058` softcapped logits.
2. **Milestone 1 — `ash` BDA + `Q8_0` Single-Token (`M = 1`) Engine:** Bring up the 48-visit loop using only `F32`/`BF16` + `Q8_0` against `Inkling-2-Mini-Q8_0.gguf`. Verify `< 1e-3` logit parity (watch out for near-tie top-8 router flips around `2e-6`, which are normal in BF16!).
3. **Milestone 2 — `.fwink` Native `NVFP4` + `MXFP8` Repacker & Wave32 Kernels:** Swap the expert slabs to native `NVFP4` (layers `0..19`) and `MXFP8` (layers `20..23`) using the SoA split + `2 × E2M1` INT8 / FP16 WMMA kernels.
4. **Milestone 3 — Turn On `DSpark` (`M = 8` Verify) + `.ikv` Snapshot Mounts:** Wire `dspark_taps` into the 3-layer drafter + 16-slot rollback-free conv rings, then record the `[Draft 7 -> Verify 8 -> Accept/Advance on GPU]` loop.

For a practical reference on configuring `Inkling-2-Mini` alongside its `mtp.safetensors` `DSpark` drafter and persistent KV cache settings on a Linux AMD Radeon stack, check out [How to Run Inkling 2 Mini on AMD Radeon AI PRO R9700](https://www.youtube.com/watch?v=GzxWr6S7oLQ), which walks through `DSpark` verification flags and local AMD serving pitfalls.
