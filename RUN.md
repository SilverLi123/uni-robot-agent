# Dobot X-Trainer Direct 模式操作手册（RUN.md）

本手册说明如何启动 **Dobot X-Trainer** 的 **Direct 模式**（`--mode direct`）：纯 RGB 视觉（`--no-depth`）、FK/IK 运动学与 MuJoCo 全路径碰撞预检控制双臂完成任务，同时提供实时 Web Dashboard 监控。

---

## 1. 整体架构速览

系统将**机械臂硬件服务**（`environment.server`，默认端口 `18760`）与**AI 大脑 + Web Dashboard**（`uni-robot-agent run`，默认端口 `18770`）拆分为两个独立进程，通过 HTTP（`--env-url`）通信：

```text
方案一：双机分离部署（Dobot 工作站跑硬件，Mac/笔记本跑 Agent + Dashboard）
  [Dobot Linux 工作站]                    [SSH 隧道]              [Mac / 笔记本]
  environment.server (:18760)  <======>  127.0.0.1:18760  <====  uni-robot-agent run
    ├─ 双臂 TCP + 双夹爪串口                                        ├─ 调度大模型（agy / codex / claude）
    ├─ 3 台 RealSense D405 纯 RGB                                 └─ Web Dashboard (:18770)
    └─ MuJoCo IK + 碰撞预检

方案二：单机全栈部署（所有进程全部跑在 Dobot 工作站上）
  [Dobot Linux 工作站]
  终端 1：environment.server (127.0.0.1:18760)
  终端 2：uni-robot-agent run --env-url http://127.0.0.1:18760 --monitor (:18770)
```

> **核心规则：启动一次 `environment.server` = 1 局任务（1 个 Episode）。**
> 只要 Agent 调用了 `finish` 或运行中断，当前服务端这局就已关闭，后续请求会被拒绝。每次开始新任务前，务必先在终端 1 `Ctrl-C` 停掉旧服务，并换一个新的 `--output-dir` 重启 `server.py`。

---

## 2. 上机前安全与环境检查清单

每次给真机上电运行 `--execute` 前，先核对以下 4 项：

1. **物理工作区**：清空桌面杂物、留足双臂活动空间，把**硬件急停按钮放在手边**。
2. **设备独占检查**：确认工作站上没有其他示教器程序、LeRobot 脚本或 TUI 在占用双臂、`/dev/ttyUSB*` 或 RealSense 相机。
3. **离线体检**（在运行 Agent 的机器上进入 `<REPO_ROOT>` 执行）：
   ```bash
   .venv/bin/uni-robot-agent doctor --integration dobot_xtrainer
   ```
4. **先只读、后上电**：动过相机、USB 线或标定参数后，必须先用 `--read-only`（不加 `--execute`）启动，确认 3 路画面、关节读数与三角测量无误后再上电动作。

---

## 3. 方案一：双机分离部署（Dobot 跑硬件，Mac/笔记本跑 Agent 与界面）

适合场景：像我们现在这样在远程笔记本上用 `agy_cli` 登录态、大屏看 Dashboard 和调试代码。按 **3 个终端**顺序启动：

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

### 终端 3（Mac / 笔记本）：启动 Agent 与 Web Dashboard

在笔记本仓库根目录 `<REPO_ROOT>` 下执行（以 `agy_cli` 原生登录为例）：

```bash
env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE \
  ENV_URL=http://127.0.0.1:18760 \
  ROBOT_ID=dobot-xtrainer-01 \
  TOOL_PROFILE=direct \
  MONITOR_PORT=18770 \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent agy_cli \
  --model gemini-4-neon-medium \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

上面脚本等价于直接执行完整 CLI：

```bash
env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE \
  .venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer \
  --env-url http://127.0.0.1:18760 \
  --robot-id dobot-xtrainer-01 \
  --tool-profile direct \
  --no-sam3 \
  --output-dir outputs/xtrainer_agent_runs \
  --monitor --monitor-host 127.0.0.1 --monitor-port 18770 \
  --agent agy_cli \
  --model gemini-4-neon-medium \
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
- 工作站上的模型后端二选一就绪：
  - **用 `--agent agy_cli`**：工作站已安装并登录 `agy` CLI；
  - **用 `--agent codex` 或 `--agent claude_code`**：配置好 `UNI_ROBOT_AGENT_API_KEY`、`--provider-url` 和 `--provider-profile`。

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

### 终端 2（Dobot 工作站）：直接在工作站启动 Agent 与 Dashboard

因为两个进程都在工作站本机 `127.0.0.1` 上，**不需要开 `18760` SSH 隧道**：

```bash
env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE \
  ENV_URL=http://127.0.0.1:18760 \
  ROBOT_ID=dobot-xtrainer-01 \
  TOOL_PROFILE=direct \
  MONITOR_PORT=18770 \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent agy_cli \
  --model gemini-4-neon-medium \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

*(如果工作站上改用 `codex` 或 `claude_code`，按第 5 节 B 的命令运行。)*

### 方案二在哪里看 Dashboard？
- **在工作站显示器本机查看**：浏览器直接打开 `http://127.0.0.1:18770`。
- **想从另一台笔记本远程偷看画面（可选）**：在笔记本开一条只转发 `18770` 网页端口的 SSH 隧道，然后笔记本浏览器打开 `http://127.0.0.1:18770`：
  ```bash
  ssh -N -L 18770:127.0.0.1:18770 <USER>@<DOBOT_HOST>
  ```

---

## 5. 怎么切换模型与 Agent 后端

所有 Agent 后端分为两大阵营：

### A. 原生登录型（`--agent agy_cli`）
- 认证方式：直接复用本机 `agy` 登录状态，执行 `agy models` 查看可用模型名。
- **必须注意**：`agy_cli` 禁止传入 `UNI_ROBOT_AGENT_PROVIDER_URL` / `--provider-url` / `--provider-profile`，运行前请加 `env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE`（或先 `unset`）。
- **思考强度参数规则**：模型名里已经带档位后缀（例如 `gemini-4-neon-medium`）时，**不要**再传 `--agy-effort`；只有不带后缀的基础模型名才能搭配 `--agy-effort low|medium|high`。

### B. API Key + 接口地址型（`--agent codex` / `--agent claude_code`）

接 DeepSeek、通义千问、OmniRouter 或第三方中转站时使用，关键是配对好 `--provider-profile`（完整列表见 [docs/providers.md](docs/providers.md)）：

```bash
# 示例 1：用 Codex 后端接 Chat Completions 接口（如 DeepSeek / Aliyun / OmniRouter）
export UNI_ROBOT_AGENT_API_KEY="<API_KEY>"

ENV_URL=http://127.0.0.1:18760 \
ROBOT_ID=dobot-xtrainer-01 \
TOOL_PROFILE=direct \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent codex \
  --model "<MODEL_NAME>" \
  --provider-url "<PROVIDER_URL>" \
  --provider-profile deepseek.chat_completions \
  --codex-web-search disabled \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

```bash
# 示例 2：用 Claude Code 后端接 Anthropic Messages 接口（passthrough.messages / aliyun.messages / omnirouter.messages）
export UNI_ROBOT_AGENT_API_KEY="<API_KEY>"

ENV_URL=http://127.0.0.1:18760 \
ROBOT_ID=dobot-xtrainer-01 \
TOOL_PROFILE=direct \
  ./scripts/dobot_xtrainer/run_remote_agent.sh \
  --agent claude_code \
  --model "<MODEL_NAME>" \
  --provider-url "<PROVIDER_URL>" \
  --provider-profile passthrough.messages \
  --tool-return-mode immediate \
  --episode-timeout-s 600
```

### 正式上机前 1 秒离线自检（`--validate-config`）

自己改过参数、换过模型后，先在命令末尾加上 `--validate-config`（或 `--print-config`）试跑一次——**不连真机、不花 token、1 秒检查参数冲突**：

```bash
env -u UNI_ROBOT_AGENT_PROVIDER_URL -u UNI_ROBOT_AGENT_PROVIDER_PROFILE \
  .venv/bin/uni-robot-agent run \
  --integration dobot_xtrainer \
  --env-url http://127.0.0.1:18760 \
  --robot-id dobot-xtrainer-01 \
  --tool-profile direct \
  --no-sam3 \
  --output-dir outputs/xtrainer_agent_runs \
  --monitor --monitor-host 127.0.0.1 --monitor-port 18770 \
  --agent agy_cli \
  --model gemini-4-neon-medium \
  --tool-return-mode immediate \
  --episode-timeout-s 600 \
  --validate-config
```

---

## 6. 怎么切换「真机 / MuJoCo 仿真 / 假硬件」

Agent 端命令完全不用改，只需改终端 1 启动 `environment.server` 时的一个参数：

| 后端类型 | `server.py` 参数 | 说明 |
|---|---|---|
| **真机**（默认） | *（不加 `--mujoco` 和 `--fake-hardware`）* | 连接 `192.168.5.1/2`、`/dev/ttyUSB0/1`、3 台 D405 |
| **MuJoCo 物理仿真** | `--mujoco --task-preset pick_place_red_cube` | 在 MuJoCo 里跑同款 33 Hz Direct 接口仿真场景 |
| **离线假硬件** | `--fake-hardware` | 内存模拟关节与合成画面，适合纯测通信和 UI 链路 |

---

## 7. 事后回放与常见报错速查

### 回放已跑完的历史记录

每次运行的日志、每步实拍图和模型交互都会保存在运行 `uni-robot-agent` 的那台机器上的 `outputs/xtrainer_agent_runs/<run目录>`（重点文件：`result.json`、`trajectory.jsonl`、`images/`、`agy_cli/stream.jsonl`），可随时重开网页回放：

```bash
.venv/bin/uni-robot-agent monitor --run-dir outputs/xtrainer_agent_runs/<run目录>
```

### 常见报错与处理

| 报错现象 | 原因 | 解决方法 |
|---|---|---|
| `The episode no longer accepts requests` | 上一局已经结束，服务端还停在旧 episode | 终端 1 `Ctrl-C`，换一个新的 `--output-dir` 重启 `server.py` |
| `agy_cli ... does not accept --provider-url` | 终端里残留了 `UNI_ROBOT_AGENT_PROVIDER_URL` | 执行 `unset UNI_ROBOT_AGENT_PROVIDER_URL UNI_ROBOT_AGENT_PROVIDER_PROFILE` 或在命令前加 `env -u ...` |
| `--model ... conflicts with --effort` | 所选模型名已带档位后缀（如 `-medium`） | 去掉 `--agy-effort`，或用 `agy models` 选不带后缀的模型名 |
| `Connection refused` (`127.0.0.1:18760`) | 终端 1 服务未起，或方案一的 SSH 隧道断了 | 检查终端 1 日志，重新建立 `ssh -N -L 18760:127.0.0.1:18760 <USER>@<DOBOT_HOST>` |
| 启动报串口或 RealSense 打开失败 | 其他进程占用了 `/dev/ttyUSB*` 或相机 | 先停掉工作站上的其他控制脚本/TUI，再用 `--read-only` 试一次 |
| 现场需要紧急停机 | 轨迹偏离或有碰撞风险 | 立即拍下物理**急停按钮**；在终端 1 按 `Ctrl-C` 停服务时机械臂会自动下电锁刹，不会掉臂 |
