# MQTT to MySQL Server Script

这个目录提供一套服务器侧脚本，用来：

- 订阅 MQTT `spectrometer/data`
- 接收光谱 JSON 消息
- 保存到 MySQL
- 按需导出为 CSV

## 1. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r server/requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r server\requirements.txt
```

## 2. 创建数据库

先准备 MySQL 数据库，例如：

```sql
CREATE DATABASE spectrum CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

然后初始化表：

```bash
python -m server.mqtt_pg_service --dsn "mysql://root:password@127.0.0.1:3306/spectrum" init-db
```

## 3. 启动监听

```bash
python -m server.mqtt_pg_service \
  --dsn "mysql://root:password@127.0.0.1:3306/spectrum" \
  listen \
  --host 124.222.92.233 \
  --port 1883 \
  --topic spectrometer/data
```

说明：

- 默认 MQTT 地址就是 `124.222.92.233:1883`
- 默认 topic 是 `spectrometer/data`
- 使用 `id` 做主键，QoS 1 重复消息会走 `upsert`
- 你本地用 DBeaver 直接连服务器 MySQL 即可管理

也可以用环境变量：

```bash
export DATABASE_URL="mysql://root:password@127.0.0.1:3306/spectrum"
export MQTT_HOST="124.222.92.233"
export MQTT_PORT="1883"
export MQTT_TOPIC="spectrometer/data"
python -m server.mqtt_pg_service listen
```

## 4. 导出 CSV

```bash
python -m server.mqtt_pg_service \
  --dsn "mysql://root:password@127.0.0.1:3306/spectrum" \
  export \
  --output ./exports/spectrum_records.csv
```

只导出最近 100 条：

```bash
python -m server.mqtt_pg_service \
  --dsn "mysql://root:password@127.0.0.1:3306/spectrum" \
  export \
  --output ./exports/spectrum_records.csv \
  --limit 100
```

## 5. DBeaver 连接信息

- Host: 你的服务器公网 IP
- Port: `3306`
- Database: `spectrum`
- Username: 你的 MySQL 用户
- Password: 你的 MySQL 密码

## 6. 建议部署

- 用 `systemd` 或 `supervisor` 常驻运行 `listen`
- MySQL 和监听脚本放同一台服务器
- 服务器安全组或防火墙只放行你的本地 IP 到 `3306`
