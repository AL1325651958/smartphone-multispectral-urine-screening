# 当前 APP 分类模型

应用运行 `ClassificationEnsembleModel`，模型资产为 `UrinaryClassificationEnsemble.json`。最终阈值为 0.31，与论文主模型和 Python 的 `classification_ensemble_model.pkl` 一致。

模型为 3 路局部核 SVM 主分支（总权重 0.75）与 6 路辅助分支（总权重 0.25）。辅助分支包含 4 个 CatBoost、1 个独立局部核 SVM、1 个 9→32→16→1 tanh 感知机。全部 9 个成员按保存权重融合。

`SpectrumPredictionService` 只加载该模型。旧预测记录仍按原 `ModelId`、评分和阈值读取，不会被改写为新模型的结果。主页显示可读名称，记录中使用稳定模型标识。

## 核验

```powershell
dotnet test APP7341.Tests/APP7341.Tests.csproj
```

41 项测试包含原记录兼容性、无效输入检查，以及原 Python 集成与 C# 的 863 组评分和标签比较。500 条原始光谱与 363 条合成输入只用于验证导出计算，不是新临床验证。

## 构建

Android 工具链位于 `E:/VisualStudioShare/Android`。为避开 Android 打包器对中文工程路径的限制，先将源码复制到临时英文目录（排除 bin、obj、APP7341.Tests），再执行：

```powershell
dotnet build APP7341.csproj -f net10.0-android -p:TargetFrameworks=net10.0-android -p:AndroidSdkDirectory=E:/VisualStudioShare/Android/android-sdk -p:JavaSdkDirectory=E:/VisualStudioShare/Android/openjdk/jdk-21.0.8 -c Release
```

Windows 目标为 `net10.0-windows10.0.19041.0`。当前 Android Release APK 位于上一级 `交付/APP7341.apk`。构建与单元测试不等于已在手机上完成硬件联调。
