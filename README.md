# TCASH Miner

Windows x64 上的 TCASH 主网 CUDA 矿池客户端，使用 Equihash (200,9) 和 BLAKE3。基于 [TCASH Desktop 0.5.1](https://git.tcash.one/tcash/tcash-desktop/src/tag/v0.5.1) 与 CUDA-DJEZO 改进的社区版本。可独立编译，不需要安装 Desktop 或同步全节点。

## 编译

本版针对计算能力 **7.5** 的 NVIDIA 显卡编译，在 GTX 1660 Ti 上测试过。需要 64 位 Windows、NVIDIA 驱动、CUDA Toolkit 12.6、Visual Studio 2022 的 C++ 桌面开发组件及 Node.js 20 或更新版本。构建脚本使用 `CUDA_PATH` 和 `vswhere.exe`，运行时仅使用 Node.js 内置模块。

在 PowerShell 中执行以下命令。

```powershell
git clone https://github.com/bs202562/tcash_miner.git
cd tcash_miner
.\build.cmd
.\build\batchwide\tcash-fast.exe --devices
node --test test/pool.test.cjs
```

构建、设备枚举和离线测试都不会连接矿池。

## 开始和停止挖矿

将你自己的 **TCASH 主网 tcpq1 公开收款地址** 单独写入项目根目录下的 `receive-address.txt`，或通过环境变量 `TCASH_ADDRESS` 传入。环境变量优先。不要填写助记词、私钥或钱包密码。收款地址文件已加入 .gitignore。请自行核对收款地址，程序只检查格式。

```powershell
$env:TCASH_DEVICE = "0"
$env:TCASH_WORKER = "cuda01"
$env:TCASH_POOL = "stratum+tcp://pool.tcash.one:3334"
node mine.cjs
```

以上环境变量显示的是默认值。默认矿池使用明文 TCP，矿池会收到公开地址与矿工名。也支持配置提供 TLS 的 Stratum 矿池。启动后会占用所选显卡进行全速计算，请留意温度和用电。按 **Ctrl+C** 停止。程序不设置开机自启，不会管理钱包，也不会调整显卡频率或功率上限。

每 10 秒输出一行 JSON。rate 和 rate5 是最近 60 秒和 5 分钟的本地 Sol/s。accepted 是矿池确认的份额数，rejected 是拒绝数，discarded 是切换任务时在本地丢弃的旧份额，pending 是等待回复的提交。重连时仍未确认的提交记入 unacknowledged。份额确认不代表已向钱包付款。

## 优化与测试结果

- 把显存传输和十轮 GPU 运算录入 CUDA Graph，每批处理 4 组输入，两个页锁定缓冲区交替使用。
- 用先进先出队列关联头、任务和目标，避免为每个 nonce 单独等待主机往返。
- 将第 8 轮每个输出桶的容量从 624 提高到 768，调整最后一轮共享内存布局。原实现对一个公开样本漏掉的解在这张卡上可恢复。有限容量仍可能导致漏解。

开发机上的两轮对照测试使用相同的 2,048 个输入，第二轮调换顺序。每轮另有 48 次预热。表中功耗为 nvidia-smi 采样的显卡功耗。

| GTX 1660 Ti | 平均 Sol/s | 平均 W | Sol/J |
| --- | ---: | ---: | ---: |
| Desktop 平衡模式 | 209.24 | 86.53 | 2.418 |
| Desktop 全速模式 | 283.58 | 103.94 | 2.728 |
| batchwide | 291.95 | 105.46 | 2.768 |

在这组短测里，batchwide 比原平衡档快约 39.5%，比原全速档快约 3%。实际结果取决于设备、驱动及负载。算力增幅不能直接换算为结算收益。

## 独立验证与基准测试

Python 3.10 或以上版本用于可选的离线验证。验证器重新计算 BLAKE3 叶节点，检查 512 个索引的唯一性、树顺序、九轮碰撞和零根。以下命令对照官方固定输入，再校验一轮基准测试的全部输出。

```powershell
python -m pip install --target lab/verify/.deps -r lab/verify/requirements.txt
node vectors.cjs batchwide
python lab/verify/verify.py lab/results/batchwide-vectors.jsonl --baseline lab/verify/official-vectors.jsonl --min-solutions 5
node bench.cjs batchwide 2048 repeat
python lab/verify/verify.py lab/results/repeat.jsonl --min-solutions 1
```

基准测试固定使用 CUDA 设备 0。计时前请停止其他 GPU 任务。若要和官方矿工对比，请将 `TCASH_STOCK` 设为自行取得的官方 `tcash-pool-cuda.exe` 的完整路径，再运行以下脚本。测试记录只保存在本地 `lab/results` 目录。

```powershell
foreach ($order in 'd','e') {
    $modes = if ($order -eq 'd') { 'balanced','full','batchwide' } else { 'batchwide','full','balanced' }
    foreach ($mode in $modes) {
        $label = "$mode-$order"
        node bench.cjs $mode 2048 $label
        if ($LASTEXITCODE) { throw "Benchmark failed" }
    }
}
foreach ($order in 'd','e') {
    foreach ($mode in 'balanced','full','batchwide') {
        $base = "lab/results/$mode-$order"
        python lab/verify/verify.py "$base.jsonl" --min-solutions 1 | Set-Content -Encoding ascii "$base.verified"
        if ($LASTEXITCODE) { throw "Verification failed" }
    }
}
node compare.cjs
```

## 许可与来源

CUDA 求解器及其修改版遵循 [GPL v3](LICENSE)。上游作者、依赖和修改记录见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
