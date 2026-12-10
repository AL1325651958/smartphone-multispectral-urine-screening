# Spectrometer BLE 对接文档

## 1. 设备基础信息

- 设备名称：`Spectrometer`
- 连接方式：`BLE GATT`
- 参数格式：`UTF-8` 文本，`key=value;key=value`
- 实时光谱数据格式：`UTF-8` 文本，`key=value,key=value`

## 2. 服务与特性 UUID

### 2.1 光谱数据服务

- Service UUID：`6E400001-B5A3-F393-E0A9-E50E24DCCA9E`
- Characteristic UUID：`6E400003-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`READ` + `NOTIFY`

用途：

- 上报当前一次采样的光谱数据

数据示例：

```text
F1=123,F2=456,F3=789,F4=321,F5=654,F6=111,F7=222,F8=333,IR=444
```

字段说明：

- `F1`：415nm
- `F2`：445nm
- `F3`：480nm
- `F4`：515nm
- `F5`：555nm
- `F6`：590nm
- `F7`：630nm
- `F8`：680nm
- `IR`：红外通道

### 2.2 配置服务

- Service UUID：`7E400001-B5A3-F393-E0A9-E50E24DCCA9E`

配置状态特性：

- Characteristic UUID：`7E400002-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`READ` + `NOTIFY`

用途：

- 上报当前 WiFi / MQTT 基本配置状态

状态示例：

```text
wifi=Yiyang,mqtt=124.222.92.233,port=1883,topic=NANJ
```

配置写入特性：

- Characteristic UUID：`7E400003-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`WRITE`

用途：

- 写入 WiFi / MQTT 配置

写入格式：

```text
wifi_ssid=Yiyang;wifi_pass=lly20030601;mqtt_host=124.222.92.233;mqtt_port=1883;mqtt_user=;mqtt_pass=;mqtt_topic=NANJ
```

支持字段：

- `wifi_ssid`
- `wifi_pass`
- `mqtt_host`
- `mqtt_port`
- `mqtt_user`
- `mqtt_pass`
- `mqtt_topic`

错误返回：

```text
error=bad_config
```

### 2.3 AS7341 参数服务

- Service UUID：`8E400001-B5A3-F393-E0A9-E50E24DCCA9E`

AS7341 状态特性：

- Characteristic UUID：`8E400002-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`READ` + `NOTIFY`

用途：

- 上报当前 AS7341 与补光参数

状态示例：

```text
atime=100;astep=999;gain=64;sensor_led_current=20;sensor_led_enable=0;fill_light_enable=1;fill_light_brightness=10
```

AS7341 写入特性：

- Characteristic UUID：`8E400003-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`WRITE`

用途：

- 写入 AS7341 和补光参数

写入示例：

```text
atime=100;astep=999;gain=64;sensor_led_current=20;sensor_led_enable=0;fill_light_enable=1;fill_light_brightness=10
```

支持字段：

- `atime`
- `astep`
- `gain`
- `sensor_led_current`
- `sensor_led_enable`
- `fill_light_enable`
- `fill_light_brightness`

字段说明：

- `gain` 支持：`0.5 / 1 / 2 / 4 / 8 / 16 / 32 / 64 / 128 / 256 / 512`
- `sensor_led_enable`：AS7341 板载 LED 开关，`0/1`
- `fill_light_enable`：
  - `1`：补光灯默认常亮
  - `0`：进入触摸翻转模式
- `fill_light_brightness`：补光灯亮度百分比，`0~100`

错误返回：

```text
error=bad_as7341_config
```

### 2.4 设备参数上报服务

- Service UUID：`9E400001-B5A3-F393-E0A9-E50E24DCCA9E`

设备参数上报特性：

- Characteristic UUID：`9E400002-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`READ` + `NOTIFY`

用途：

- 专门上报当前设备完整参数
- 适合上位机连接后一次性读取当前设备配置
- 配置变化后会自动通知更新

返回格式：

```text
key=value;key=value;key=value...
```

示例：

```text
device_name=Spectrometer;device_info_service_uuid=9E400001-B5A3-F393-E0A9-E50E24DCCA9E;device_info_char_uuid=9E400002-B5A3-F393-E0A9-E50E24DCCA9E;readings_service_uuid=6E400001-B5A3-F393-E0A9-E50E24DCCA9E;readings_char_uuid=6E400003-B5A3-F393-E0A9-E50E24DCCA9E;config_service_uuid=7E400001-B5A3-F393-E0A9-E50E24DCCA9E;config_status_char_uuid=7E400002-B5A3-F393-E0A9-E50E24DCCA9E;config_write_char_uuid=7E400003-B5A3-F393-E0A9-E50E24DCCA9E;as7341_service_uuid=8E400001-B5A3-F393-E0A9-E50E24DCCA9E;as7341_status_char_uuid=8E400002-B5A3-F393-E0A9-E50E24DCCA9E;as7341_write_char_uuid=8E400003-B5A3-F393-E0A9-E50E24DCCA9E;wifi_ssid=Yiyang;mqtt_host=124.222.92.233;mqtt_port=1883;mqtt_topic=NANJ;atime=100;astep=999;gain=64;sensor_led_current=20;sensor_led_enable=0;fill_light_enable=1;fill_light_brightness=10
```

当前包含字段：

- `device_name`
- `device_info_service_uuid`
- `device_info_char_uuid`
- `readings_service_uuid`
- `readings_char_uuid`
- `config_service_uuid`
- `config_status_char_uuid`
- `config_write_char_uuid`
- `as7341_service_uuid`
- `as7341_status_char_uuid`
- `as7341_write_char_uuid`
- `wifi_ssid`
- `mqtt_host`
- `mqtt_port`
- `mqtt_topic`
- `atime`
- `astep`
- `gain`
- `sensor_led_current`
- `sensor_led_enable`
- `fill_light_enable`
- `fill_light_brightness`

## 3. 推荐上位机流程

连接后建议按下面顺序处理：

1. 扫描 BLE 设备名 `Spectrometer`
2. 连接设备
3. 发现 `9E400001-B5A3-F393-E0A9-E50E24DCCA9E` 服务
4. 读取 `9E400002-B5A3-F393-E0A9-E50E24DCCA9E` 特性
5. 解析当前完整参数
6. 如需实时光谱数据，订阅 `6E400003-B5A3-F393-E0A9-E50E24DCCA9E`
7. 如需配置状态变化，订阅以下特性：
   - `7E400002-B5A3-F393-E0A9-E50E24DCCA9E`
   - `8E400002-B5A3-F393-E0A9-E50E24DCCA9E`
   - `9E400002-B5A3-F393-E0A9-E50E24DCCA9E`
8. 如需修改参数，写入以下特性：
   - WiFi / MQTT 写到 `7E400003-B5A3-F393-E0A9-E50E24DCCA9E`
   - AS7341 / 补光参数写到 `8E400003-B5A3-F393-E0A9-E50E24DCCA9E`

## 4. 解析规则

设备参数和配置参数：

- 分隔符：`;`
- 键值分隔：`=`

光谱数据：

- 分隔符：`,`
- 键值分隔：`=`

建议：

- 上位机按字符串字典方式解析
- 遇到未知字段时直接忽略，方便后续协议扩展

## 5. 注意事项

- 单次 BLE 文本尽量不要设计得过长
- 如果客户端 MTU 限制比较严格，建议优先 `READ`，不要只依赖 `NOTIFY`
- 当前协议为纯文本协议，适合快速联调
- 如果后续字段继续增多，建议升级为 JSON 或拆分为多个参数特性
