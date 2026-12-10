# MQTT 上传至上位机对接文档

本文档说明 APP7341 手机端保存光谱记录时，通过 MQTT 上传给上位机的对接方式。

## 1. MQTT 连接信息

- 服务器地址：`124.222.92.233`
- 端口：`1883`
- 用户名：无
- 密码：无
- Topic：`NANJ`
- QoS：`1`，即 `At least once`
- Retain：`false`
- ClientId 格式：`APP7341-{随机GUID}`

上位机只需要连接同一个 MQTT Broker，并订阅主题 `NANJ` 即可接收 APP 上传的数据。

## 2. 上传触发时机

APP 在用户点击保存按钮后执行以下流程：

1. 校验编号、温度、光谱数据。
2. 生成一条本地光谱记录。
3. 先保存到手机本地。
4. 通过 MQTT 发布 JSON 数据到 `NANJ`。
5. 上传成功后，本地记录状态标记为 `Uploaded`。
6. 上传失败时，本地记录保留，状态标记为 `Failed`，并保存失败原因。

注意：MQTT 发布失败不会删除本地数据，历史记录仍然可以查看和导出。

## 3. 上位机订阅示例

### Python 示例

```python
import json
import paho.mqtt.client as mqtt

HOST = "124.222.92.233"
PORT = 1883
TOPIC = "NANJ"

def on_connect(client, userdata, flags, rc):
    print("connected:", rc)
    client.subscribe(TOPIC, qos=1)

def on_message(client, userdata, msg):
    text = msg.payload.decode("utf-8")
    data = json.loads(text)
    print("topic:", msg.topic)
    print("编号:", data.get("number"))
    print("保存时间:", data.get("savedAt"))
    print("光谱:", data.get("spectrum"))
    print("设备信息:", data.get("deviceParameters"))

client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message
client.connect(HOST, PORT, 60)
client.loop_forever()
```

### mosquitto_sub 调试命令

```bash
mosquitto_sub -h 124.222.92.233 -p 1883 -t NANJ -q 1 -v
```

## 4. 消息格式

APP 上传的数据为 UTF-8 JSON 字符串，当前字段如下：

```json
{
  "id": "11111111-1111-1111-1111-111111111111",
  "number": "A-01",
  "temperature": 23.5,
  "remark": "样本备注",
  "savedAt": "2026-06-17T15:30:00+08:00",
  "spectrum": {
    "F1": 123,
    "F2": 456,
    "F3": 789,
    "F4": 321,
    "F5": 654,
    "F6": 111,
    "F7": 222,
    "F8": 333,
    "IR": 444
  },
  "rawData": "F1=123,F2=456,F3=789,F4=321,F5=654,F6=111,F7=222,F8=333,IR=444",
  "deviceParameters": {
    "device_name": "Spectrometer",
    "wifi_ssid": "Yiyang",
    "mqtt_host": "124.222.92.233",
    "mqtt_port": "1883",
    "mqtt_topic": "NANJ",
    "atime": "100",
    "astep": "999",
    "gain": "64",
    "sensor_led_current": "20",
    "sensor_led_enable": "0",
    "fill_light_enable": "1",
    "fill_light_brightness": "10"
  }
}
```

## 5. 字段说明

### 基础字段

| 字段 | 类型 | 是否必有 | 说明 |
| --- | --- | --- | --- |
| `id` | string | 是 | APP 生成的记录唯一 ID，GUID 格式。 |
| `number` | string | 是 | 用户输入的编号，允许重复，但不能为空。 |
| `temperature` | number/null | 否 | 用户输入的温度，未填写时为 `null`。 |
| `remark` | string/null | 否 | 用户输入的备注，未填写时为 `null`。 |
| `savedAt` | string | 是 | APP 保存时间，ISO 8601 格式，带时区。 |
| `spectrum` | object | 是 | 已解析的光谱通道数据。 |
| `rawData` | string | 是 | BLE 原始光谱文本。 |
| `deviceParameters` | object | 是 | 保存时刻的设备参数快照。 |

### 光谱字段

| 字段 | 说明 |
| --- | --- |
| `F1` | AS7341 F1 通道。 |
| `F2` | AS7341 F2 通道。 |
| `F3` | AS7341 F3 通道。 |
| `F4` | AS7341 F4 通道。 |
| `F5` | AS7341 F5 通道。 |
| `F6` | AS7341 F6 通道。 |
| `F7` | AS7341 F7 通道。 |
| `F8` | AS7341 F8 通道。 |
| `IR` | 红外通道。 |

### 设备参数字段

`deviceParameters` 来自 BLE 设备参数服务。如果完整设备参数还没收到，APP 会用已收到的设备状态和 AS7341 状态做兜底。

常见字段如下：

| 字段 | 说明 |
| --- | --- |
| `device_name` | 设备名称，通常为 `Spectrometer`。 |
| `device_info_service_uuid` | 设备信息 BLE Service UUID。 |
| `device_info_char_uuid` | 设备信息 BLE Characteristic UUID。 |
| `readings_service_uuid` | 光谱数据 BLE Service UUID。 |
| `readings_char_uuid` | 光谱数据 BLE Characteristic UUID。 |
| `config_service_uuid` | 设备配置 BLE Service UUID。 |
| `config_status_char_uuid` | 设备配置状态 Characteristic UUID。 |
| `config_write_char_uuid` | 设备配置写入 Characteristic UUID。 |
| `as7341_service_uuid` | AS7341 配置 BLE Service UUID。 |
| `as7341_status_char_uuid` | AS7341 状态 Characteristic UUID。 |
| `as7341_write_char_uuid` | AS7341 配置写入 Characteristic UUID。 |
| `wifi_ssid` | 设备当前 WiFi 名称。 |
| `mqtt_host` | 设备端 MQTT 服务器地址。 |
| `mqtt_port` | 设备端 MQTT 端口。 |
| `mqtt_topic` | 设备端 MQTT 主题。 |
| `atime` | AS7341 ATIME 参数。 |
| `astep` | AS7341 ASTEP 参数。 |
| `gain` | AS7341 增益。 |
| `sensor_led_current` | AS7341 板载 LED 电流。 |
| `sensor_led_enable` | AS7341 板载 LED 开关，`0/1`。 |
| `fill_light_enable` | 触摸补光允许开关，`0/1`。 |
| `fill_light_brightness` | IO10 补光 PWM 亮度百分比，范围 `0~100`。 |

## 6. 上位机处理建议

- 以 `id` 作为单条记录的唯一标识，避免 QoS 1 导致重复消息时重复入库。
- `number` 允许重复，不建议作为唯一主键。
- `savedAt` 带时区，上位机入库时建议同时保存原始字符串和转换后的本地时间。
- `deviceParameters` 字段可能随固件升级继续增加，上位机解析时应允许未知字段。
- `temperature` 和 `remark` 是可选字段，需要兼容 `null`。
- `spectrum` 中缺失的通道应按异常数据处理；正常情况下 APP 会固定上传 `F1` 到 `F8` 和 `IR`。

## 7. APP 端实现位置

- MQTT 发布实现：`Records/MqttSpectrumPublisher.cs`
- MQTT JSON 序列化：`Records/SpectrumRecordJson.cs`
- 保存与上传流程：`Records/SpectrumRecordService.cs`
- 记录数据结构：`Records/SpectrumRecord.cs`
- 保存时设备参数快照：`Ble/DeviceParameterSnapshot.cs`

## 8. 异常与状态

APP 本地记录包含上传状态，但 MQTT 消息本身不上传该状态。

本地状态含义：

| 状态 | 说明 |
| --- | --- |
| `Pending` | 已保存，准备上传。 |
| `Uploaded` | MQTT 发布成功。 |
| `Failed` | MQTT 发布失败，失败原因保存在本地记录中。 |

当前 MQTT 连接超时时间为 8 秒。发布失败时不会自动阻塞用户继续使用 APP。
