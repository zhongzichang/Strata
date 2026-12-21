# Qwen4-35B-A3B UD-IQ4_XS · Strata HIP · RX 7900 XTX

这部分内容已经并入原来的 setup 布局：模型数据在
`/home/zzc/projs/Niko1221/Strata-data`，主配置、启动脚本和日志在
`/home/zzc/projs/Niko1221/Strata/terminal`。原来的 `.strata` Balanced
安装（`Qwen4-35B-A3B-Balanced.strata`、`strata-qwen4-35b-a3b-balanced.json`
等）保持不动，两套配置共存。

引擎：`build-hip-q4lite/strata`（Strata 0.1.74.2，HIP/gfx1100，
`q4_lite` geometry）。`terminal/engine/strata-qwen4-gguf` 是指向它的
符号链接，配置文件用这个稳定路径。

## 快速开始

```sh
cd /home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs

./start-qwen4.sh        # 默认用 terminal/strata-qwen4-35b-a3b-ud-iq4-xs.json（UD，金标 KL0.0207）
./status-qwen4.sh
./stop-qwen4.sh

# 或者 setup 风格的前台启动（终端关闭即停止）
../run-qwen4-35b-a3b-ud-iq4-xs.sh
```

服务监听 `127.0.0.1:8080`，模型 ID `qwen4-35b-a3b-ud-iq4_xs`。
API Key 默认开启，请求带 `Authorization: Bearer <key>` 或
`x-api-key: <key>`；当前 key 在 `run/api-key.txt`（600 权限），
权威值在运行配置的 `"api_key"` 字段。

```sh
KEY=$(cat /home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs/run/api-key.txt)
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' -H "Authorization: Bearer $KEY" \
  -d '{"model":"qwen4-35b-a3b-ud-iq4_xs","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

## 合并后的文件

```
terminal/
├── strata-qwen4-35b-a3b-ud-iq4-xs.json   主配置：256K + kv-resident 32768
├── run-qwen4-35b-a3b-ud-iq4-xs.sh        前台启动脚本（setup 风格）
├── strata-qwen4-35b-a3b-ud-iq4-xs.log    引擎日志（追加）
├── engine/strata-qwen4-gguf -> ../../build-hip-q4lite/strata
└── qwen4-ud-iq4-xs/
    ├── start-qwen4.sh / stop-qwen4.sh / status-qwen4.sh
    ├── bench-qwen4.py / bench-long.py
    ├── configs/          A/B 和 128K 变体（见下表）
    ├── prep/             prep-qwen4.sh / mtp-prep.sh
    ├── logs/             serve.out、A/B 启动日志、prep/ 日志
    └── run/              ready.json、health.json、api-key.txt

Strata-data/
├── models/qwen4-35b-a3b/
│   ├── Qwen4-35B-A3B-Balanced.strata      setup 原有（未改）
│   ├── Qwen4-35B-A3B-MTP.strata           setup 原有（未改）
│   ├── Qwen4-35B-A3B-PLE-Q8_0.gguf        setup 原有（未改）
│   ├── Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   本套 GGUF 主体 20.5GB
│   ├── Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf  PLE 表 11.5GB（GGUF 路线）
│   ├── trunk40-UD-IQ4_XS.gguf             40 层 trunk 视图
│   ├── expert-profile-40x256.bin          均匀专家 profile
│   ├── draft_vocab-full.bin               全词表草稿子集源文件
│   ├── mtp-rt-ud-iq4-xs/                  MTP 运行时（2026-12-07 权重；Q8_0 + Q4_0 草稿头）
│   ├── mtp-rt-ud-iq4-xs-1205/             旧（2026-12-05）权重运行时备份，A/B 对照用
│   ├── mtp-bf16-ud-iq4-xs/                BF16 MTP 原始张量与打包文件（2026-12-07 权重）
│   ├── mtp-bf16-ud-iq4-xs-1205/           旧权重张量备份（约 2.5GB，可删）
│   └── tokenizer-hf-ud-iq4-xs/            HF tokenizer 原件（临时）
└── packs/qwen4-35b-a3b-ud-iq4-xs/         iq_pack 输出（dense.bin + tokenizer）
```

`mtp-bf16-ud-iq4-xs/` 和 `tokenizer-hf-ud-iq4-xs/` 是准备阶段的输入，
不影响运行；磁盘紧张时可以删除。`prep/` 里的脚本可以重新生成它们。
两个 `-1205` 后缀的目录是 2026-12-10 升级前的旧 MTP 权重备份，确认新权重
没问题后可以整个删掉；`configs/qwen4-mtp-1205.json` 就是让服务用旧权重启动
的对照配置。

## 配置变体

| 文件 | 用途 |
|---|---|
| `terminal/strata-qwen4-35b-a3b-ud-iq4-xs.json` | **默认**：UD-IQ4_XS 4.0bpw，金标 KL0.0207（24GB 卡上保真度最高，找 bug/写码首选），256K + `--kv-resident 32768`，10,240 专家全驻留 |
| `terminal/strata-gsq-rco-q3k.json` | GSQ-RCO-Q3_K 3.5bpw + Q8 词表（显存余量 +3.7GB，速度同档，金标 KL 0.050） |
| `terminal/strata-gsq-rco-q3kxl.json` | GSQ-RCO-Q3_K_XL 4.0bpw（K 系最高保真 KL 0.034，短任务 −6%） |
| `terminal/strata-gsq-rco-iq3xxs-pleq8.json` | GSQ-RCO-IQ3_XXS 3.25bpw + Q8 词表（短任务最快） |
| `terminal/strata-gsq-rco-iq3s.json` | GSQ-RCO-IQ3_S 3.5bpw（带 `STRATA_SPEC_COST=1`） |
| `configs/qwen4-128k.json` | 128K，无 kv-resident，专家全驻留 |
| `configs/qwen4-256k-nokvres.json` | 256K，无 kv-resident（9,430 专家，短解码较慢） |
| `configs/qwen4-256k-nogfx11.json` | 256K + `STRATA_GFX11_DEFAULTS=0` 对照 |
| `configs/qwen4-spec2.json` | `--spec 2` 对照 |
| `configs/qwen4-prefill4096.json` | `--prefill 4096` 对照 |
| `configs/qwen4-no-mtp-q4.json` | 关闭 `--mtp-q4 head` 对照 |
| `configs/qwen4-mtp-1205.json` | 用旧（2026-12-05）MTP 草稿层权重的对照配置 |
| `configs/qwen4-baseline.json` | 最早的保守配置 |

启动任意变体：`./start-qwen4.sh configs/qwen4-spec2.json`。
变体配置里各自带有一份 API key 副本；轮换 key 时记得更新实际启动的那个。

## 已开启的优化

| 参数 | 说明 |
|---|---|
| `--spec 3` `--spec-min-p 0.5` | MTP 草稿深度，实测优于 spec 2 |
| `--mtp-q4 head` | 草稿头 Q4_0：272.8 MiB/step（原 397.9），多剩约 398MiB 显存 |
| `--prefill auto` | 自动选 32768 token 分块 |
| `--kv int8` | 256K KV 约 3.1GiB |
| `--kv-resident 32768` | 旧 KV 页流到锁定内存，256K 下仍保留全部 10,240 专家 |
| `--expert-cache auto` | 10,240 专家槽全部驻留（16.25GiB） |
| `STRATA_HIPBLASLT_TUNING` | `gfx1100-hipblaslt-100401.txt`，日志确认 43 行生效 |
| `STRATA_SCORES_THREAD=1` | gfx1100 长提示词精确打分 |
| PLE 自动驻留 | 10.7GiB 表锁定在 RAM |
| gfx11 默认开关 | 24 个精确开关 + 11 个矩阵核/WMMA 开关（实测保留更好） |

## 实测（本机单次，greedy / 温度 0.7）

| 配置 | 短对话解码 | 4K 提示词 | 16K 提示词 |
|---|---:|---:|---:|
| 256K + kv-resident（默认） | 136.0 / 131.8 tok/s | 2,195 tok/s | 3,672 tok/s |
| 128K | 136.5 / 134.4 | 2,252 | 3,735 |
| 256K 无 kv-resident | 116.2 / 116.7 | 2,310 | 3,675 |
| `STRATA_GFX11_DEFAULTS=0` | 148.6 / 149.8 | 1,208 | 1,416 |

长提示词（`bench-long.py 280000 4`，实际 254,606 token）：

| 配置 | 254K 提示词 | 之后解码 | 专家槽 |
|---|---:|---:|---:|
| 256K + kv-resident | **3,909 tok/s**（65.1s） | 54.9 tok/s | 10,240 |
| 256K 无 kv-resident | 3,947 tok/s（64.5s） | 50.5 tok/s | 9,430 |

MTP 短对话接受率约 75–80%。社区关于“gfx11 默认开关让 MTP 接受率归零”
的说法在本机 0.1.74.2 + Qwen4 上没有复现：默认开关与关闭后接受率都在
75–80%，关闭只带来约 9% 短解码提升，却损失 45–61% 提示词速度。

## MTP 草稿层升级（2026-12-10）

Qwen 在 2026-12-07 换了 MTP 草稿层的权重（HF 修订 `e45bb952`，
“Update MTP weights (1207)”），仓库已经钉住这个修订和 31 个张量的
SHA-256。本机之前用的是 2026-12-05 从旧修订 `849378c8` 建出来的运行时；
这次按仓库的新 pin 重建：

- 31 个 `mtp.*` 张量共 1.72 GB，从 ModelScope 取到（同一份权重；这台机器
  连 Hugging Face 只有约 0.8 MB/s，ModelScope 约 3 MB/s）。每个张量都按
  仓库钉住的 SHA-256 逐个校验，换过内容的源会直接报错而不是被使用。
- `mtp_pack.py --experts q8_0` → `mtp_rt.py` 重建。文件布局与旧运行时逐项
  相同：dense 66 MiB + experts 816 MiB，共 883 MiB。
- 新运行时直接放在原路径 `mtp-rt-ud-iq4-xs`，主配置和启动脚本都不用改；
  旧运行时备份为 `mtp-rt-ud-iq4-xs-1205`，旧张量备份为
  `mtp-bf16-ud-iq4-xs-1205`，对照配置是 `configs/qwen4-mtp-1205.json`。
- `prep/prep-qwen4.sh` 已改成新修订 + ModelScope 源，重新准备时会得到同样的
  2026-12-07 权重。

A/B 测量（同引擎 0.1.74.2，`--spec 3 --spec-min-p 0.5 --mtp-q4 head`，
greedy，8080 单请求，热身后跑 2 轮取平均；旧 = `qwen4-mtp-1205.json`，
新 = 主配置）：

| 任务（greedy） | 旧解码 tok/s | 旧接受率 | 新解码 tok/s | 新接受率 | 变化 |
|---|---:|---:|---:|---:|---:|
| 短对话，128 token | 143.5 | 80.5% | 136.6 | 68.7% | −4.8% |
| 代码，192 token | 160.4 | 85.3% | 170.8 | 91.0% | +6.5% |
| SQL，192 token | 156.2 | 85.0% | 171.2 | 89.7% | +9.6% |
| agent 步骤，192 token | 126.2 | 76.3% | 133.0 | 68.8% | +5.4% |
| 四项几何平均 | | | | | **+4.1%** |

- 4K 提示词后解码 128 token：旧 133.2（80.0%）/ 新 139.0（86.2%）；
  16K 后：旧 125.0（85.2%）/ 新 123.4（74.7%）。两轮用了不同 nonce 避开
  会话缓存命中，只作参考。
- 提示词速度不变：4K 约 2,125–2,280 tok/s，16K 约 3,621–3,632 tok/s。
- chat / code / SQL / agent 四项的 greedy 回答哈希新旧完全一致，说明验证
  路径和最终输出没有变，差异只在草稿命中和解码速度上。

结论：新权重在代码、SQL、agent 类任务上更好，简单闲聊略差，四个短任务
净 +4.1%。日常主要是简单对话的话可以继续用 `configs/qwen4-mtp-1205.json`
启动旧权重；否则保持默认（新权重）。

## 注意事项

1. **启动环境**：`start-qwen4.sh` 设置 `STRATA_OOMD_ROOM=0`，保留页缓存，
   重启约 20 秒；否则服务端会丢掉约 21GB 缓存，启动变成约 90 秒的 SSD 读取。
2. **旧 HIP 已删除**：2026-12-05 清掉了 Ubuntu 的 HIP 5.7 头文件/运行库和
   旧 ROCm 5.7 支撑库；现在只有 ROCm 10.1。`libllvm17t64` 仍被 Mesa 使用，
   不要对它执行 `apt autoremove`。
3. **磁盘写回死锁**：准备 53GB 模型时 `/dev/sda` 的 flush 工作线程曾卡死，
   `echo 0 | sudo tee /sys/block/sda/queue/wbt_lat_usec` 可解开（重启后失效）。
4. **量化**：24GB 卡上 UD-IQ4_XS 才能让全部专家驻留；UD-Q4_K_XL 会有专家
   回落到内存，解码更慢。
5. 服务只绑定 `127.0.0.1`；局域网访问在启动命令加 `--host 0.0.0.0` 并保留 key。
6. **会话缓存（2026-12-07 修复）**：会话缓存本来就在系统内存里；服务端按
   本机内存自动给的预算是 32000 MiB（约 31GiB）。启动日志里
   “engine alone stops at 8192 MiB” 是引擎自己的自动上限，只在没有显式传
   `--conversation-cache-mib` 时生效。之前落盘不是内存不够，而是默认
   `--conversation-cache-slots 4` 只能停 4 个会话，第 5 个就把最旧的驱逐并
   写盘；56–59K token 的 SATA 落盘要 17–19 秒，客户端容易超时/取消（看起来
   像服务崩溃）。现在主配置和 7 个变体都设了 `--conversation-cache-slots 12`，
   并保留 `--conversation-spill-dir /home/zzc/.cache/strata-qwen4-conversation-spill`
   （NVMe）作为溢出兜底。实测连续 5 个 136K token 会话全部停在内存
   （10.8GB，`evictions=0`，NVMe 目录只有 `.lock`，没有落盘）。超过 12 个
   会话或超过 32GiB 才会驱逐/落盘；要更多会话可继续提高 slots，必要时显式
   加 `--conversation-cache-mib`（服务端自动预算上限是 RAM 的 25%，显式值
   优先，注意给引擎和 PLE 留空间）。内存紧张时反而应降低 slots 或预算。
7. **GPU 暂停日志**：若出现 `the graphics driver paused the GPU for N ms
   ... Linux moved memory the GPU uses`，这是主机内存回收导致的 GPU 暂停，
   不是崩溃；单次可能 2–3 秒。可提高 `--vram-reserve-mib`（如 1024）或按
   `docs/AMD_HIP.md` 在 `env` 里加 `HSA_USERPTR_FOR_PAGED_MEM=0` /
   `GPU_PINNED_MIN_XFER_SIZE=1048576` 观察。

## 重新构建引擎

```sh
cd /home/zzc/projs/Niko1221/Strata
cmake -S engine -B build-hip-q4lite \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm/core-10.1 \
  -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.1 \
  -DCMAKE_HIP_FLAGS="-I/opt/rocm/core-10.1/include -I/opt/rocm/core-10.1/hsa/include --rocm-path=/opt/rocm/core-10.1 --rocm-device-lib-path=/opt/rocm/core-10.1/lib/llvm/amdgcn/bitcode"
cmake --build build-hip-q4lite --target strata -j 12
```

`terminal/engine/strata-qwen4-gguf` 是指向 `build-hip-q4lite/strata` 的
符号链接，重新编译后自动指向新二进制。
