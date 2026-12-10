# Dobot X-Trainer Direct 模式操作手册（RUN.md）

本手册说明如何启动 **Dobot X-Trainer** 的 **Direct 模式**（`--mode direct`）：纯 RGB 视觉（`--no-depth`）、FK/IK 运动学与 MuJoCo 全路径碰撞预检控制双臂完成任务，同时提供实时 Web Dashboard 监控。

---

## 0. 快速启动器（推荐，1 个终端搞定全流程）

如果不想每次手动开 3 个终端并记住长命令，可以直接使用 [launch.py](scripts/dobot_xtrainer/launch.py)（支持**终端交互问答 + 一行快捷命令 + 历史 `--replay` 回放**，自动完成服务端拉起、SSH 隧道、`/info` 健康探测和退出清理）：

1. **首次准备本地配置（`.env.*` 已被 `.gitignore` 忽略，不会上传密钥或主机地址）**：
   ```bash
   cp scripts/dobot_xtrainer/profile.env.example .env.myrelay
   # 编辑 .env.myrelay，填入 AGENT_MODEL / UNI_ROBOT_AGENT_PROVIDER_URL / UNI_ROBOT_AGENT_API_KEY 等
   ```

2. **交互向导启动（不记任何参数）**：
   ```bash
   .venv/bin/python scripts/dobot_xtrainer/launch.py
   ```

3. **一行快捷命令**：
   ```bash
   # 假硬件秒测新中转站（5 轮）
   .venv/bin/python scripts/dobot_xtrainer/launch.py --env fake --profile myrelay --max-turns 5

   # 本机 MuJoCo 3D 物理仿真
   .venv/bin/python scripts/dobot_xtrainer/launch.py --env sim --profile myrelay --preset pick_place_red_cube

   # 方案一：远程真机（自动起工作站 server.py + SSH 隧道 + 安全确认）
   .venv/bin/python scripts/dobot_xtrainer/launch.py --env real-remote --safety steady --profile myrelay --task "把蓝色长方体放进浅蓝色框"

   # 方案二：在 Dobot 工作站本机全栈运行
   .venv/bin/python scripts/dobot_xtrainer/launch.py --env real-local --safety steady --profile myrelay

   # 离线预览命令 / 1 秒校验配置 / 回放最近 1~2 次实验
   .venv/bin/python scripts/dobot_xtrainer/launch.py --env fake --profile myrelay --dry-run
   .venv/bin/python scripts/dobot_xtrainer/launch.py --env fake --profile myrelay --validate
   .venv/bin/python scripts/dobot_xtrainer/launch.py --replay
   .venv/bin/python scripts/dobot_xtrainer/launch.py --replay 2
   ```

> 若需要排查底层细节或手动分终端运行，可继续阅读下文第 1–7 节完整拆解。

---

## 1. 整体架构速览

系统将**机械臂硬件服务**（`environment.server`，默认端口 `18760`）与**AI 大脑 + Web Dashboard**（`uni-robot-agent run`，默认端口 `18770`）拆分为两个独立进程，通过 HTTP（`UNI_ROBOT_AGENT_ENV_URL` / `--env-url`）通信：

```text
方案一：双机分离部署（Dobot 工作站跑硬件，Mac/笔记本跑 Agent + Dashboard）
  [Dobot Linux 工作站]                    [SSH 隧道]              [Mac / 笔记本]
  environment.server (:18760)  <======>  127.0.0.1:18760  <====  uni-robot-agent run
    ├─ 双臂 TCP + 双夹爪串口                                        ├─ 读取 UNI_ROBOT_AGENT_* 环境变量
    ├─ 3 台 RealSense D405 纯 RGB                                 ├─ 调度大模型（codex / claude_code 等）
    └─ MuJoCo IK + 碰撞预检                                       └─ Web Dashboard (:18770)

方案二：单机全栈部署（所有进程全部跑在 Dobot 工作站上）
  [Dobot Linux 工作站]
  终端 1：environment.server (127.0.0.1:18760)
  终端 2：uni-robot-agent run --monitor (:18770)（通过 UNI_ROBOT_AGENT_ENV_URL 连本机 18760）
```

> **核心规则：启动一次 `environment.server` = 1 局任务（1 个 Episode）。**
> 只要 Agent 调用了 `finish` 或运行中断，当前服务端这局就已关闭，后续请求会被拒绝。每次开始新任务前，务必先在终端 1 `Ctrl-C` 停掉旧服务，并换一个新的 `--output-dir` 重启 `server.py`。

---

## 2. 上机前安全与环境检查清单

每次给真机上电运行 `--execute` 前，先核对以下 4 项：

1. **物理工作区**：清空桌面杂物、留足双臂活动空间，把**硬件急停按钮放在手边**。
2. **设备独占检查**：确认工作站上没有其他示教器程序、LeRobot 脚本或 TUI 在占用双臂、`/dev/ttyUSB*` 或 RealSense 相机。
3. **设置环境变量并做离线体检**（在运行 Agent 的机器上进入 `<REPO_ROOT>` 执行）：
   ```bash
   export UNI_ROBOT_AGENT_API_KEY="<你的API_KEY>"
   export UNI_ROBOT_AGENT_PROVIDER_URL="<你的API接口地址，例如 https://api.deepseek.com/v1>"
   export UNI_ROBOT_AGENT_ENV_URL="http://127.0.0.1:18760"

   .venv/bin/uni-robot-agent doctor --integration dobot_xtrainer
   ```
4. **先只读、后上电**：动过相机、USB 线或标定参数后，必须先用 `--read-only`（不加 `--execute`）启动，确认 3 路画面、关节读数与三角测量无误后再上电动作。

---

## 3. 方案一：双机分离部署（Dobot 跑硬件，Mac/笔记本跑 Agent 与界面）

适合场景：Dobot 工作站只负责实时硬件驱动，你在远程 Mac/笔记本上配置 API 环境变量、大屏看 Dashboard 和调试任务。按 **3 个终端**顺序启动：

### 终端 1（Dobot 工作站）：启动真机硬件服务

SSH 登录到 Dobot 工作站，进入工作站仓库目录（`cd <DOBOT_REPO_ROOT>`），按当前阶段选下面 **A / B / C 之一**：

1. **A 档 — 只读体检（电机不上电，绝对安全）**
   ```bash
   .venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
     --mode direct \
     --read-only \
     --host 127.0.0.1 \
     --port 18760 \
     --output-dir /tmp/xtrainer_readonly_check \
     --instruction "Read-only camera and joint check."
   ```

2. **B 档 — 保守低速空中试动（新环境/大改动后首动用）**
   ```bash
   .venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
     --mode direct \
     --execute \
     --reset-on-start \
     --ramp-step 0.005 \
     --ramp-max-steps 200 \
     --max-joint-delta 0.08 \
     --max-step-pos-m 0.025 \
     --host 127.0.0.1 \
     --port 18760 \
     --output-dir /tmp/xtrainer_real_smoke_01 \
     --instruction "Move left arm 3cm up, close and reopen left gripper, then return to reset pose."
   ```

3. **C 档 — 稳态桌面抓放（日常实验推荐）**
   ```bash
   .venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
     --mode direct \
     --execute \
     --reset-on-start \
     --ramp-step 0.01 \
     --ramp-max-steps 150 \
     --max-joint-delta 0.15 \
     --max-step-pos-m 0.05 \
     --host 127.0.0.1 \
     --port 18760 \
     --output-dir /tmp/xtrainer_real_run_01 \
     --instruction "Pick up the blue cuboid and place it inside the light blue bin without collisions."
   ```

> **服务端默认行为说明**：`--mode direct` 会自动加载真机手眼标定表 `uni_robot_agent/integrations/dobot_xtrainer/sim/assets/xtrainer_handeye_calibration.json`、默认关闭深度（纯 RGB）、默认连接 `left_robot_ip=192.168.5.1`、`right_robot_ip=192.168.5.2`、`left_gripper_port=/dev/ttyUSB1`、`right_gripper_port=/dev/ttyUSB0`，且夹爪默认放宽单步全行程（`--max-gripper-delta 1.0`）并按 `0.1/tick` 平滑开合。

### 终端 2（Mac / 笔记本）：建立 SSH 端口转发隧道

保持该终端窗口开启：

```bash
ssh -N -L 18760:127.0.0.1:18760 <USER>@<DOBOT_HOST>
```

### 终端 3（Mac / 笔记本）：配置标准环境变量并启动 Agent + Dashboard

在笔记本仓库根目录 `<REPO_ROOT>` 下导出标准 `UNI_ROBOT_AGENT_*` 环境变量后运行：

```bash
export UNI_ROBOT_AGENT_API_KEY="<你的API_KEY>"
export UNI_ROBOT_AGENT_PROVIDER_URL="<你的API接口地址，例如 https://api.deepseek.com/v1>"
export UNI_ROBOT_AGENT_ENV_URL="http://127.0.0.1:18760"

ROBOT_ID=dobot-xtrainer-01 \
TOOL_PROFILE=direct \
MONITOR_PORT=18770 \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent codex \
  --model "<模型名称>" \
  --provider-profile deepseek.chat_completions \
  --codex-web-search disabled \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

如果不经过包装脚本，直接调用完整 CLI 完全等价（会自动读取上面 3 个环境变量）：

```bash
.venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer \
  --robot-id dobot-xtrainer-01 \
  --tool-profile direct \
  --no-sam3 \
  --output-dir outputs/xtrainer_agent_runs \
  --monitor --monitor-host 127.0.0.1 --monitor-port 18770 \
  --agent codex \
  --model "<模型名称>" \
  --provider-profile deepseek.chat_completions \
  --codex-web-search disabled \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

- 如需临时换任务而不想改终端 1 的 `--instruction`，直接在终端 3 末尾追加 `--instruction "新的任务描述"`。
- 浏览器打开 **`http://127.0.0.1:18770`** 即可实时查看 Dashboard（3 路相机、工具调用、三维定位与机械臂状态）。

---

## 4. 方案二：单机全栈部署（所有东西都跑在 Dobot 工作站上）

适合场景：直接用接在 Dobot 工作站上的显示器/键鼠操作，或者不需要笔记本长期挂隧道跑任务。

### 工作站前置条件
- 工作站 `.venv` 已安装 `uni-robot-agent` 及真机依赖（`mujoco`、`pyserial`、`pyrealsense2`）。
- 在工作站终端里配置好标准 API 环境变量（`UNI_ROBOT_AGENT_API_KEY`、`UNI_ROBOT_AGENT_PROVIDER_URL`）。

### 终端 1（Dobot 工作站）：启动硬件服务

在工作站 `<DOBOT_REPO_ROOT>` 下启动 `environment.server`（A/B/C 档与方案一完全相同，例如 C 档稳态运行）：

```bash
.venv/bin/python -m uni_robot_agent.integrations.dobot_xtrainer.environment.server \
  --mode direct \
  --execute \
  --reset-on-start \
  --ramp-step 0.01 \
  --ramp-max-steps 150 \
  --max-joint-delta 0.15 \
  --max-step-pos-m 0.05 \
  --host 127.0.0.1 \
  --port 18760 \
  --output-dir /tmp/xtrainer_real_run_01 \
  --instruction "Pick up the blue cuboid and place it inside the light blue bin without collisions."
```

### 终端 2（Dobot 工作站）：配置环境变量并直接启动 Agent 与 Dashboard

因为两个进程都在工作站本机 `127.0.0.1` 上，**不需要开 `18760` SSH 隧道**：

```bash
export UNI_ROBOT_AGENT_API_KEY="<你的API_KEY>"
export UNI_ROBOT_AGENT_PROVIDER_URL="<你的API接口地址，例如 https://api.deepseek.com/v1>"
export UNI_ROBOT_AGENT_ENV_URL="http://127.0.0.1:18760"

.venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer \
  --robot-id dobot-xtrainer-01 \
  --tool-profile direct \
  --no-sam3 \
  --output-dir outputs/xtrainer_agent_runs \
  --monitor --monitor-host 127.0.0.1 --monitor-port 18770 \
  --agent codex \
  --model "<模型名称>" \
  --provider-profile deepseek.chat_completions \
  --codex-web-search disabled \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

### 方案二在哪里看 Dashboard？
- **在工作站显示器本机查看**：浏览器直接打开 `http://127.0.0.1:18770`。
- **想从另一台笔记本远程查看画面（可选）**：在笔记本开一条只转发 `18770` 网页端口的 SSH 隧道，然后笔记本浏览器打开 `http://127.0.0.1:18770`：
  ```bash
  ssh -N -L 18770:127.0.0.1:18770 <USER>@<DOBOT_HOST>
  ```

---

## 5. 标准环境变量、模型切换与参数校验

### A. 常用标准环境变量一览

CLI 会自动读取以下环境变量（如果命令行同时传了 `--env-url` / `--provider-url` 等参数，则以命令行参数为准）：

| 环境变量 | 含义 | 示例 |
|---|---|---|
| `UNI_ROBOT_AGENT_API_KEY` | 模型服务商 API Key（`codex` / `claude_code` 必填） | `export UNI_ROBOT_AGENT_API_KEY="<你的API_KEY>"` |
| `UNI_ROBOT_AGENT_PROVIDER_URL` | 模型服务接口 Base URL | `export UNI_ROBOT_AGENT_PROVIDER_URL="https://api.deepseek.com/v1"` |
| `UNI_ROBOT_AGENT_ENV_URL` | 机械臂硬件/仿真环境地址（可省去 `--env-url`） | `export UNI_ROBOT_AGENT_ENV_URL="http://127.0.0.1:18760"` |
| `UNI_ROBOT_AGENT_OUTPUT_DIR` | 默认运行日志保存根目录 | `export UNI_ROBOT_AGENT_OUTPUT_DIR="outputs/xtrainer_agent_runs"` |

### B. 不同服务商与 Agent 后端配对参考

换模型时，只需更新 `UNI_ROBOT_AGENT_API_KEY`、`UNI_ROBOT_AGENT_PROVIDER_URL`、`--model` 和匹配的 `--provider-profile`（完整列表见 [docs/providers.md](docs/providers.md)）：

| 模型服务格式 | `--agent` | `--provider-profile` | 说明 |
|---|---|---|---|
| **OpenAI Responses 原生** | `codex` | `passthrough.responses`（可省略，默认） | 官方或兼容 OpenAI Responses API |
| **DeepSeek / 通义 / 月之暗面 / 中转 Chat Completions** | `codex` | `deepseek.chat_completions` / `aliyun.chat_completions` / `moonshot.chat_completions` / `omnirouter.chat_completions` | 建议加 `--codex-web-search disabled` |
| **Anthropic Messages 原生** | `claude_code` | `passthrough.messages`（可省略，默认） | Claude 系列 Messages 接口 |
| **阿里云 / OmniRouter Messages** | `claude_code` | `aliyun.messages` / `omnirouter.messages` | 经网关转接的 Messages 接口 |

示例——切换到 `claude_code` 后端：

```bash
export UNI_ROBOT_AGENT_API_KEY="<你的API_KEY>"
export UNI_ROBOT_AGENT_PROVIDER_URL="<你的Messages接口地址>"
export UNI_ROBOT_AGENT_ENV_URL="http://127.0.0.1:18760"

.venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer \
  --robot-id dobot-xtrainer-01 \
  --tool-profile direct \
  --no-sam3 \
  --output-dir outputs/xtrainer_agent_runs \
  --monitor --monitor-host 127.0.0.1 --monitor-port 18770 \
  --agent claude_code \
  --model "<模型名称>" \
  --provider-profile passthrough.messages \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

> **补充（可选）**：如果某台机器使用的是本机原生登录的 `--agent agy_cli`（不走 API Key），需先 `unset UNI_ROBOT_AGENT_PROVIDER_URL`，通过 `agy models` 选模型，且不要把 `--agy-effort` 与带档位后缀的模型名混用。

### C. 正式上机前 1 秒离线自检（`--validate-config`）

自己换过模型或改过参数后，在正式命令末尾加上 `--validate-config`（或 `--print-config`）试跑一次——**不连真机、不花 token、1 秒检查环境变量和协议是否匹配**：

```bash
.venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer \
  --robot-id dobot-xtrainer-01 \
  --tool-profile direct \
  --no-sam3 \
  --output-dir outputs/xtrainer_agent_runs \
  --monitor --monitor-host 127.0.0.1 --monitor-port 18770 \
  --agent codex \
  --model "<模型名称>" \
  --provider-profile deepseek.chat_completions \
  --codex-web-search disabled \
  --tool-return-mode immediate \
  --episode-timeout-s 600 \
  --validate-config
```

输出 `Configuration valid` 后，去掉 `--validate-config` 即可正式运行。

---

## 6. 怎么切换「真机 / MuJoCo 仿真 / 假硬件」

Agent 端命令与环境变量完全不用改，只需改终端 1 启动 `environment.server` 时的一个参数：

| 后端类型 | `server.py` 参数 | 说明 |
|---|---|---|
| **真机**（默认） | *（不加 `--mujoco` 和 `--fake-hardware`）* | 连接 `192.168.5.1/2`、`/dev/ttyUSB0/1`、3 台 D405 |
| **MuJoCo 物理仿真** | `--mujoco --task-preset pick_place_red_cube` | 在 MuJoCo 里跑同款 33 Hz Direct 接口仿真场景 |
| **离线假硬件** | `--fake-hardware` | 内存模拟关节与合成画面，适合纯测通信和 UI 链路 |

---

## 7. 事后回放与常见报错速查

### 回放已跑完的历史记录

每次运行的日志、每步实拍图和模型交互都会保存在运行 `uni-robot-agent` 的那台机器上的 `outputs/xtrainer_agent_runs/<run目录>`（重点文件：`result.json`、`trajectory.jsonl`、`images/`、`telemetry/`），可随时重开网页回放：

```bash
.venv/bin/uni-robot-agent monitor --run-dir outputs/xtrainer_agent_runs/<run目录>
```

### 常见报错与处理

| 报错现象 | 原因 | 解决方法 |
|---|---|---|
| `The episode no longer accepts requests` | 上一局已经结束，服务端还停在旧 episode | 终端 1 `Ctrl-C`，换一个新的 `--output-dir` 重启 `server.py` |
| `--env-url or UNI_ROBOT_AGENT_ENV_URL is required` | 既没传 `--env-url` 也没设环境变量 | `export UNI_ROBOT_AGENT_ENV_URL="http://127.0.0.1:18760"` |
| 报错缺 API Key / `--provider-url` | 未配置服务商认证环境变量 | 检查 `export UNI_ROBOT_AGENT_API_KEY` 与 `UNI_ROBOT_AGENT_PROVIDER_URL` 是否已在当前终端生效 |
| 协议不匹配 / 请求 400/404 | `--provider-profile` 与接口地址格式不一致 | 对照第 5 节 B 与 [docs/providers.md](docs/providers.md) 修改 `--provider-profile`，并用 `--validate-config` 校验 |
| `Connection refused` (`127.0.0.1:18760`) | 终端 1 服务未起，或方案一的 SSH 隧道断了 | 检查终端 1 日志，重新建立 `ssh -N -L 18760:127.0.0.1:18760 <USER>@<DOBOT_HOST>` |
| 启动报串口或 RealSense 打开失败 | 其他进程占用了 `/dev/ttyUSB*` 或相机 | 先停掉工作站上的其他控制脚本/TUI，再用 `--read-only` 试一次 |
| `agy_cli ... does not accept --provider-url` | 用 `agy_cli` 时终端残留了 `UNI_ROBOT_AGENT_PROVIDER_URL` | 改用 `codex`/`claude_code`，或执行 `unset UNI_ROBOT_AGENT_PROVIDER_URL` |
| 现场需要紧急停机 | 轨迹偏离或有碰撞风险 | 立即拍下物理**急停按钮**；在终端 1 按 `Ctrl-C` 停服务时机械臂会自动下电锁刹，不会掉臂 |
