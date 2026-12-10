# 手持光谱仪项目技术说明

## 1. 项目概述

本项目基于 `ESP32-S3`，构建一个带本地显示、BLE 配置、WiFi/MQTT 参数管理、电池检测以及触摸补光控制的手持式光谱仪。

当前核心能力包括：

- 使用 `AS7341` 采集 8 个可见光通道加 1 个红外通道
- 使用 `ST7789` 屏幕实时显示柱状光谱图
- 使用 `BLE` 广播设备并提供数据、设备配置、传感器配置三个服务
- 使用 `Preferences/NVS` 在片内持久化保存 WiFi、MQTT 和 AS7341 参数
- 使用 `MAX17048` 读取电池电压与电量
- 使用 `IO4` 触摸输入控制 `IO10` PWM 补光灯

---

## 2. 文件结构

### 2.1 主程序

- [7341.ino](C:/Users/13256/Desktop/7341/7341.ino)

职责：

- 硬件初始化
- AS7341 数据采集
- TFT UI 绘制
- BLE 服务创建与参数交互
- WiFi 参数加载与连接
- 触摸补光逻辑
- MAX17048 状态读取

### 2.2 电量计驱动

- [MAX17048.h](C:/Users/13256/Desktop/7341/MAX17048.h)
- [MAX17048.cpp](C:/Users/13256/Desktop/7341/MAX17048.cpp)

职责：

- 提供 `MAX17048` 的最小驱动封装
- 支持电压、电量百分比、版本号、快速启动、复位、休眠

---

## 3. 硬件接口定义

### 3.1 AS7341 光谱传感器

- I2C 总线：`Wire`
- `SDA = GPIO18`
- `SCL = GPIO17`

采集的通道映射：

- `F1 = 415nm`
- `F2 = 445nm`
- `F3 = 480nm`
- `F4 = 515nm`
- `F5 = 555nm`
- `F6 = 590nm`
- `F7 = 630nm`
- `F8 = 680nm`
- `IR = NIR`

### 3.2 MAX17048 电量计

- I2C 总线：`Wire1`
- `SDA = GPIO8`
- `SCL = GPIO9`

说明：

- 电量计与 AS7341 使用两条独立 I2C 总线
- 启动时会进行 `fuelWire` 地址扫描，用于确认设备是否在线

### 3.3 触摸与补光

- 触摸输入：`GPIO4`
- 补光灯输出：`GPIO10`

当前策略：

- 使用 `touchRead(GPIO4)` 读取触摸值
- 触摸阈值：`50000`
- 当触摸值大于阈值时视为触摸成立
- 补光灯输出使用 PWM
  - 频率：`10kHz`
  - 分辨率：`8-bit`
  - 占空比：`26/255`，约 `10%`

### 3.4 TFT 显示屏

- 驱动库：`TFT_eSPI`
- 屏幕逻辑尺寸：`320 x 172`
- 当前以横屏方式工作

---

## 4. 软件架构

### 4.1 启动流程

`setup()` 的主要流程如下：

1. 初始化串口
2. 初始化 TFT，并播放开机动画
3. 绘制主界面框架
4. 从 `Preferences` 读取设备配置
5. 从 `Preferences` 读取 AS7341 配置
6. 初始化 WiFi 模式并尝试连接默认或已保存热点
7. 初始化 BLE 三个服务
8. 初始化 AS7341
9. 初始化触摸/PWM 补光灯
10. 扫描并初始化 MAX17048
11. 绘制状态区

### 4.2 主循环

`loop()` 的主要流程如下：

1. 读取 AS7341 所有通道数据
2. 更新触摸补光状态
3. 更新柱状图
4. 将当前光谱数据通过 BLE 通知发送
5. 刷新 `BLE / WiFi / MQTT / BAT` 状态显示

---

## 5. 显示与交互设计

这是本项目最重要的交互部分。

### 5.1 开机动画

开机动画不是静态 Logo，而是“光谱扫描”样式：

- 居中显示两行标题：`Handheld / Spectrum`
- 下方绘制一条彩色渐变光谱线
- 一条白色扫描条从左到右扫过
- 停留约 `1s`
- 然后淡出进入主界面

目的：

- 强化“光谱仪”产品感
- 在设备上电时提供明确的启动反馈

### 5.2 主界面布局

当前主界面分为两个区域：

#### 顶部状态区

总高度较小，用于提供摘要状态：

- 左上：两行标题 `Handheld / Spectrum`
- 第一行中部：电池信息 `BAT:电压V 电量%`
- 第一行右侧：`MQTT` 状态灯
- 第二行右侧：`BLE`、`WiFi` 状态灯
- 第二行中部：`Max:` 当前最大通道值或错误提示

#### 下方图表区

显示实时柱状光谱：

- 每个通道一根柱子
- 柱体颜色按真实波长近似分布
- 柱顶显示当前数值
- 柱底显示波长标签

### 5.3 状态灯语义

#### BLE

- 绿色：至少有一个 BLE 客户端已连接
- 红色：没有 BLE 客户端连接

#### WiFi

- 绿色：`WiFi.status() == WL_CONNECTED`
- 红色：未连接

#### MQTT

当前不是“真实 MQTT 在线状态”，而是“MQTT 已配置状态”：

- 青色：已经配置 `mqtt_host`
- 红色：尚未配置 `mqtt_host`

说明：

- 目前代码中还没有真正的 MQTT 客户端连接与发布逻辑
- 因此这个灯表示“配置完成”，不表示“Broker 已连接”

### 5.4 触摸补光交互

补光灯交互是即时型、连续型的：

- 用户触摸 `IO4`
- 系统周期性读取 `touchRead(IO4)`
- 如果大于阈值 `50000`
  - 认为触摸成立
  - `IO10` 输出 `10kHz / 10% duty` PWM
- 如果小于等于阈值
  - 灯熄灭

这一逻辑不是“按一次切换一次”，而是“触摸保持亮、松开熄灭”。

### 5.5 图表交互逻辑

图表为自动缩放：

- 每一帧先扫描所有通道，取最大值 `maxValue`
- 每根柱子的高度按该帧最大值映射
- `Max:` 显示当前帧最大值

优点：

- 无需手动设定量程
- 在不同光照环境下都有明显的动态变化

缺点：

- 不同帧之间不适合直接横向比较绝对高度
- 更适合观察相对光谱形状

---

## 6. BLE 交互设计

BLE 是本项目配置交互的核心。

设备广播名：

- `Spectrometer`

当前一共定义了 3 个 BLE 服务。

### 6.1 光谱数据服务

- Service UUID: `6E400001-B5A3-F393-E0A9-E50E24DCCA9E`
- Characteristic UUID: `6E400003-B5A3-F393-E0A9-E50E24DCCA9E`

用途：

- 发送当前光谱数据

数据格式：

```text
F1=123,F2=456,F3=789,F4=...,F5=...,F6=...,F7=...,F8=...,IR=...
```

属性：

- `READ`
- `NOTIFY`

### 6.2 设备配置服务

- Service UUID: `7E400001-B5A3-F393-E0A9-E50E24DCCA9E`

#### 状态特征值

- UUID: `7E400002-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`READ + NOTIFY`

返回内容示例：

```text
wifi=Yiyang,mqtt=192.168.1.10,port=1883,topic=spectrometer/data
```

#### 写入特征值

- UUID: `7E400003-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`WRITE`

写入格式：

```text
wifi_ssid=YourWiFi;wifi_pass=YourPass;mqtt_host=192.168.1.10;mqtt_port=1883;mqtt_user=user;mqtt_pass=pass;mqtt_topic=spectrometer/data
```

规则：

- 多个参数以 `;` 分隔
- 每项使用 `key=value`
- 支持部分更新

写入效果：

- 更新内存中的 `gConfig`
- 立即保存到 `Preferences`
- 触发 WiFi 重连
- 更新 BLE 状态特征值

### 6.3 AS7341 参数配置服务

- Service UUID: `8E400001-B5A3-F393-E0A9-E50E24DCCA9E`

#### 状态特征值

- UUID: `8E400002-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`READ + NOTIFY`

返回示例：

```text
atime=100;astep=999;gain=8;sensor_led_current=20;sensor_led_enable=0
```

#### 写入特征值

- UUID: `8E400003-B5A3-F393-E0A9-E50E24DCCA9E`
- 属性：`WRITE`

当前支持参数：

- `atime`
- `astep`
- `gain`
- `sensor_led_current`
- `sensor_led_enable`

写入格式示例：

```text
atime=100;astep=999;gain=64;sensor_led_current=20;sensor_led_enable=0
```

写入效果：

- 参数合法性校验
- 保存到 `Preferences`
- 若传感器已初始化，则立即调用 `applyAs7341ConfigToSensor()`
- 更新状态特征值

---

## 7. 参数持久化设计

项目使用 `Preferences`，底层为 `NVS`，分成两组命名空间。

### 7.1 设备配置命名空间

- `spec_cfg`

保存内容：

- `wifi_ssid`
- `wifi_pass`
- `mqtt_host`
- `mqtt_port`
- `mqtt_user`
- `mqtt_pass`
- `mqtt_topic`

### 7.2 AS7341 配置命名空间

- `as7341_cfg`

保存内容：

- `atime`
- `astep`
- `gain`
- `led_cur`
- `led_en`

持久化策略：

- BLE 写入成功即保存
- 下次启动时优先读取保存值
- 如果无保存值，则回落到默认值

---

## 8. AS7341 参数设计说明

### 8.1 默认参数

当前默认值：

- `ATIME = 100`
- `ASTEP = 999`
- `GAIN = 8X`
- `sensor_led_current = 20mA`
- `sensor_led_enable = false`

### 8.2 增益处理

增益采用字符串形式传输，例如：

- `0.5`
- `1`
- `2`
- `4`
- `8`
- `16`
- `32`
- `64`
- `128`
- `256`
- `512`

这样做的好处是：

- BLE 文本配置更直观
- 便于手机端直接输入
- 避免把库内部枚举值直接暴露给上位机

---

## 9. 电池管理设计

### 9.1 驱动能力

`MAX17048` 驱动提供：

- `begin()`
- `isConnected()`
- `getCellVoltage()`
- `getSoC()`
- `getVersion()`
- `quickStart()`
- `reset()`
- `sleep()`

### 9.2 UI 表现

电池信息显示格式：

```text
BAT:4.01V 78%
```

错误场景：

- 未检测到电量计：`BAT:N/A`
- 读取失败：`BAT:ERR`

---

## 10. 运行时错误处理

### 10.1 AS7341 未找到

如果 `as7341.begin()` 失败：

- 串口输出错误
- 屏幕显示 `AS7341 not found`
- 程序停在死循环中

这是硬失败，因为设备核心功能不可用。

### 10.2 光谱读取失败

如果 `readAllChannels()` 失败：

- 串口打印 `Error reading all channels!`
- 屏幕状态区显示 `Read error`
- 延时后下一轮继续尝试

### 10.3 BLE 配置写入格式错误

如果写入格式不合法：

- 设备配置服务状态特征值返回 `error=bad_config`
- AS7341 配置服务状态特征值返回 `error=bad_as7341_config`

---

## 11. 当前系统限制

### 11.1 MQTT 尚未真正连接

虽然已经支持：

- `mqtt_host`
- `mqtt_port`
- `mqtt_user`
- `mqtt_pass`
- `mqtt_topic`

但当前代码还没有：

- MQTT 客户端初始化
- MQTT 连接重试
- 光谱数据发布

因此 `MQTT` 状态灯只是“是否已配置”，不是“是否已在线”。

### 11.2 BLE 数据使用文本协议

当前光谱数据是文本：

```text
F1=...,F2=...,...
```

优点：

- 便于调试
- 手机 BLE 工具可直接查看

缺点：

- 包长度较长
- 相对二进制协议效率更低

### 11.3 图表为自动缩放

自动缩放适合观察动态变化，但不适合不同时间点的绝对量化比较。

---

## 12. 推荐后续演进方向

### 12.1 MQTT 真连接

建议增加：

- `PubSubClient`
- Broker 连接状态维护
- 断线重连
- 将光谱数据发布到 `mqtt_topic`

### 12.2 BLE 协议增强

可以考虑：

- 把光谱数据由文本改为二进制
- 为每个服务增加版本号或协议字段
- 增加校验或批量配置回执

### 12.3 触摸阈值可配置

目前 `IO4` 的触摸阈值写死为 `50000`，后续可加入 BLE 配置服务，便于不同外壳/环境下校准。

### 12.4 图表模式切换

可以增加：

- 自动缩放模式
- 固定量程模式
- 峰值保持模式

---

## 13. 使用建议

### 13.1 BLE 配置推荐流程

1. 手机连接 `Spectrometer`
2. 先写设备配置服务，配置 WiFi/MQTT
3. 再写 AS7341 配置服务，调整积分时间与增益
4. 读取状态特征值确认参数已保存

### 13.2 调参优先顺序

推荐优先调：

1. `gain`
2. `atime`
3. `astep`
4. `sensor_led_current`

原因：

- `gain / atime / astep` 决定主信号质量
- `sensor_led_current` 影响主动照明场景下的亮度

---

## 14. 关键 BLE UUID 汇总

### 光谱数据服务

- Service: `6E400001-B5A3-F393-E0A9-E50E24DCCA9E`
- Data Characteristic: `6E400003-B5A3-F393-E0A9-E50E24DCCA9E`

### 设备配置服务

- Service: `7E400001-B5A3-F393-E0A9-E50E24DCCA9E`
- Status: `7E400002-B5A3-F393-E0A9-E50E24DCCA9E`
- Write: `7E400003-B5A3-F393-E0A9-E50E24DCCA9E`

### AS7341 配置服务

- Service: `8E400001-B5A3-F393-E0A9-E50E24DCCA9E`
- Status: `8E400002-B5A3-F393-E0A9-E50E24DCCA9E`
- Write: `8E400003-B5A3-F393-E0A9-E50E24DCCA9E`

---

## 15. 总结

这个项目当前已经形成了一个比较完整的“本地采集 + 本地显示 + BLE 配置 + 参数持久化”的嵌入式交互闭环：

- 传感器侧负责采集
- 屏幕侧负责即时反馈
- BLE 侧负责参数交互
- Preferences 负责长期保存
- 触摸与补光提供了最基础的人机操作入口

从技术角度看，项目已经具备继续扩展成“BLE 配网 + MQTT 上云 + 可调传感器平台”的基础。
