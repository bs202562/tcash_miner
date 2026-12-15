# TCASH Miner

Windows x64 上的 TCASH 主网 CUDA 矿池客户端，使用 Equihash (200,9) 和 BLAKE3。基于 [TCASH Desktop 0.5.1](https://git.tcash.one/tcash/tcash-desktop/src/tag/v0.5.1) 与 CUDA-DJEZO 改进的社区版本。可独立编译，不需要安装 Desktop 或同步全节点。

## 编译

本版针对计算能力 **7.5** 的 NVIDIA 显卡编译，在 GTX 1660 Ti 上测试过。需要 64 位 Windows、NVIDIA 驱动、CUDA Toolkit 12.6、Visual Studio 2022 的 C++ 桌面开发组件及 Node.js 20 或更新版本。构建脚本使用 `CUDA_PATH` 和 `vswhere.exe`，运行时仅使用 Node.js 内置模块。

在 PowerShell 中执行以下命令。

```powershell
git clone https://github.com/bs202562/tcash_miner.git
cd tcash_miner
.\build.cmd
.\build\batchv2\tcash-fast.exe --devices
node --test test/pool.test.cjs test/streams.test.cjs
```

构建、设备枚举和离线测试都不会连接矿池。

## 开始和停止挖矿

将你自己的 **TCASH 主网 tcpq1 公开收款地址** 单独写入项目根目录下的 `receive-address.txt`，或通过环境变量 `TCASH_ADDRESS` 传入。环境变量优先。不要填写助记词、私钥或钱包密码。收款地址文件已加入 .gitignore。请自行核对收款地址，程序只检查格式。

```powershell
$env:TCASH_DEVICE = "0"
$env:TCASH_STREAMS = "3"
$env:TCASH_WORKER = "cuda01"
$env:TCASH_POOL = "stratum+tcp://pool.tcash.one:3334"
node mine.cjs
```

以上环境变量显示的是默认值。默认矿池使用明文 TCP，矿池会收到公开地址与矿工名。也支持配置提供 TLS 的 Stratum 矿池。启动后会占用所选显卡进行全速计算，请留意温度和用电。按 **Ctrl+C** 停止。程序不设置开机自启，不会管理钱包，也不会调整显卡频率或功率上限。

每 10 秒输出一行 JSON。rate 和 rate5 是最近 60 秒和 5 分钟的本地 Sol/s。accepted 是矿池确认的份额数，rejected 是拒绝数，discarded 是切换任务时在本地丢弃的旧份额，pending 是等待回复的提交。重连时仍未确认的提交记入 unacknowledged。份额确认不代表已向钱包付款。

## 0.2.0 的存储和碰撞算法

每个 CUDA 流独占一套工作区。默认使用 3 条流，每批 2 个输入，按提交顺序回收结果。设置 `$env:TCASH_STREAMS = "1"` 可减少显存占用，支持 1 至 4。工作区每套约 475 MiB，默认合计约 1.39 GiB，不含 CUDA 上下文、驱动和其他应用。旧版只使用一套约 465 MiB 的表。

- 首轮复用同一 nonce 内不变的 BLAKE3 列计算。不同 nonce 仍独立计算哈希。
- 早期碰撞桶按 16 槽交错存放。第 2 轮用一个 32 字节对齐的记录存储数据和父级索引。第 3 轮用 31 位编码父级引用，余下 1 位保存哈希残差。
- 第 5 轮改用共享内存中的前驱链。新记录与前一条直接配对，剩余配对进入队列。队列满时原线程继续计算。每块使用 512 个线程和约 30 KiB 共享内存。
- 不同版本的桶内写入顺序可能变化。固定容量仍可能漏解，验证器仅确认已找到的解。

### GTX 1660 Ti 测试

2026-12-15 的两轮离线测试按旧版、新版、新版、旧版顺序进行。每次预热 48 个输入，再计时 3,072 个。每个版本共计时 6,144 次，输入有 3,072 种。GPU 功耗按 nvidia-smi 采样积分，不含整机其他部件。

| 版本 | 计时段解数 | 平均 Sol/s | 平均 W | Sol/J | 最高温度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1.0 batchwide | 11,420 | 295.56 | 110.61 | 2.672 | 56 °C |
| 0.2.0 batchv2，3 条流 | 11,423 | 324.09 | 116.55 | 2.781 | 56 °C |

本卡算力提升约 9.65%，每焦耳解数提升约 4.06%。新版本连同预热的 11,609 个解均通过独立验证。按输入逐一比较，两轮计时段共 5 个解仅原版找到，8 个解仅新版找到。结果不能保证覆盖每个有效解，也不代表实际收益增幅。

额外的 1,024 次输入短测中，1、2、3、4 条流分别约为 311、319、325、325 Sol/s。多占用一套显存的第四条流没有明显收益。强制预取到 L1 或 L2 使本卡的 GPU 分轮合计耗时上升，未启用。

## 独立验证与基准测试

Python 3.10 或以上版本用于可选的离线验证。验证器重新计算 BLAKE3 叶节点，检查 512 个索引的唯一性、树顺序、九轮碰撞和零根。以下命令对照官方固定输入，再校验一轮基准测试的全部输出。

```powershell
python -m pip install --target lab/verify/.deps -r lab/verify/requirements.txt
node vectors.cjs batchv2
python lab/verify/verify.py lab/results/batchv2-vectors.jsonl --baseline lab/verify/official-vectors.jsonl --min-solutions 5
node bench.cjs batchv2 2048 repeat
python lab/verify/verify.py lab/results/repeat.jsonl --min-solutions 1
```

基准测试固定使用 CUDA 设备 0。计时前请停止其他 GPU 任务。若要和官方矿工对比，请将 `TCASH_STOCK` 设为自行取得的官方 `tcash-pool-cuda.exe` 的完整路径，再运行以下脚本。测试记录只保存在本地 `lab/results` 目录。

```powershell
foreach ($order in 'd','e') {
    $modes = if ($order -eq 'd') { 'balanced','full','batchv2' } else { 'batchv2','full','balanced' }
    foreach ($mode in $modes) {
        $label = "$mode-$order"
        node bench.cjs $mode 2048 $label
        if ($LASTEXITCODE) { throw "Benchmark failed" }
    }
}
foreach ($order in 'd','e') {
    foreach ($mode in 'balanced','full','batchv2') {
        $base = "lab/results/$mode-$order"
        python lab/verify/verify.py "$base.jsonl" --min-solutions 1 | Set-Content -Encoding ascii "$base.verified"
        if ($LASTEXITCODE) { throw "Verification failed" }
    }
}
node compare.cjs
```

## 许可与来源

CUDA 求解器及其修改版遵循 [GPL v3](LICENSE)。上游作者、依赖和修改记录见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
