using Microsoft.Maui.ApplicationModel;
using Plugin.BLE;
using Plugin.BLE.Abstractions;
using Plugin.BLE.Abstractions.Contracts;
using Plugin.BLE.Abstractions.Exceptions;
using System.Text;

#if ANDROID
using Android;
using Android.Content;
using Android.Locations;
using Android.OS;
#endif

namespace APP7341.Ble;

public sealed class BleService
{
    private const string TargetDeviceName = "Spectrometer";

    private static readonly Guid SpectrumServiceUuid = Guid.Parse("6E400001-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid SpectrumCharacteristicUuid = Guid.Parse("6E400003-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid DeviceServiceUuid = Guid.Parse("7E400001-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid DeviceStatusCharacteristicUuid = Guid.Parse("7E400002-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid DeviceWriteCharacteristicUuid = Guid.Parse("7E400003-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid SensorServiceUuid = Guid.Parse("8E400001-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid SensorStatusCharacteristicUuid = Guid.Parse("8E400002-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid SensorWriteCharacteristicUuid = Guid.Parse("8E400003-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid DeviceInfoServiceUuid = Guid.Parse("9E400001-B5A3-F393-E0A9-E50E24DCCA9E");
    private static readonly Guid DeviceInfoCharacteristicUuid = Guid.Parse("9E400002-B5A3-F393-E0A9-E50E24DCCA9E");

    private readonly IBluetoothLE _bluetoothLE;
    private readonly IAdapter _adapter;
    private readonly SemaphoreSlim _connectionLock = new(1, 1);
    private readonly List<ICharacteristic> _subscribedCharacteristics = new();

    private IDevice? _connectedDevice;
    private IDevice? _targetDevice;
    private ICharacteristic? _deviceStatusCharacteristic;
    private ICharacteristic? _deviceWriteCharacteristic;
    private ICharacteristic? _sensorStatusCharacteristic;
    private ICharacteristic? _sensorWriteCharacteristic;
    private ICharacteristic? _deviceInfoCharacteristic;

    public BleService()
    {
        _bluetoothLE = CrossBluetoothLE.Current;
        _adapter = CrossBluetoothLE.Current.Adapter;
        _adapter.ScanTimeout = 10000;
        _adapter.ScanMode = ScanMode.LowLatency;
        _adapter.DeviceDisconnected += OnDeviceDisconnected;
        _adapter.DeviceConnectionLost += OnDeviceConnectionLost;
    }

    public event EventHandler? Changed;

    public bool IsConnected => _connectedDevice is not null;

    public string Status { get; private set; } = "Disconnected";

    public string LatestRawData { get; private set; } = "No data received";

    public IReadOnlyDictionary<string, double> Spectrum { get; private set; } = EmptySpectrum();

    public SpectrumSample? LatestSpectrumSample { get; private set; }

    public string SpectrumError { get; private set; } = "Waiting for spectrum";

    public IReadOnlyDictionary<string, string> DeviceFields { get; private set; } =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

    public IReadOnlyDictionary<string, string> SensorFields { get; private set; } =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

    public IReadOnlyDictionary<string, string> DeviceParameters { get; private set; } =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

    public IReadOnlyDictionary<string, string> CurrentDeviceParameters =>
        DeviceParameterSnapshot.Build(DeviceParameters, DeviceFields, SensorFields);

    public async Task<bool> ConnectAsync()
    {
        await _connectionLock.WaitAsync();
        try
        {
            if (IsConnected)
            {
                SetStatus($"Connected to {GetDeviceLabel(_connectedDevice!)}");
                return true;
            }

            if (!await EnsureBluetoothReadyAsync())
            {
                return false;
            }

            _targetDevice = null;
            _adapter.ClearDeviceRegistries();
            _adapter.DeviceDiscovered += OnDeviceDiscovered;

            try
            {
                SetStatus("Scanning for device...");
                await _adapter.StartScanningForDevicesAsync();
            }
            finally
            {
                _adapter.DeviceDiscovered -= OnDeviceDiscovered;
                await StopScanningIfNeededAsync();
            }

            if (_targetDevice is null)
            {
                SetStatus("Device not found");
                return false;
            }

            await ConnectAndDiscoverAsync(_targetDevice);
            return true;
        }
        catch (DeviceConnectionException ex)
        {
            SetStatus($"Connection failed: {ex.Message}");
            return false;
        }
        catch (Exception ex)
        {
            SetStatus($"Operation failed: {ex.Message}");
            return false;
        }
        finally
        {
            _connectionLock.Release();
        }
    }

    public async Task ApplyDeviceConfigurationAsync(DeviceConfiguration configuration)
    {
        var characteristic = RequireWritableCharacteristic(
            _deviceWriteCharacteristic,
            "Device settings");
        await WritePayloadAsync(
            characteristic,
            BleProtocol.BuildDeviceConfiguration(configuration));
        await ReadCharacteristicAsync(_deviceStatusCharacteristic);
    }

    public async Task ApplySensorConfigurationAsync(SensorConfiguration configuration)
    {
        var characteristic = RequireWritableCharacteristic(
            _sensorWriteCharacteristic,
            "Sensor settings");
        await WritePayloadAsync(
            characteristic,
            BleProtocol.BuildSensorConfiguration(configuration));
        await ReadCharacteristicAsync(_sensorStatusCharacteristic);
    }

    public async Task RefreshConfigurationAsync()
    {
        EnsureConnected();
        await ReadCharacteristicAsync(_deviceStatusCharacteristic);
        await ReadCharacteristicAsync(_sensorStatusCharacteristic);
        await ReadCharacteristicAsync(_deviceInfoCharacteristic);
    }

    private async Task ConnectAndDiscoverAsync(IDevice device)
    {
        SetStatus($"Connecting to {GetDeviceLabel(device)}...");
        await _adapter.ConnectToDeviceAsync(device);
        _connectedDevice = device;
        SetStatus("Discovering services...");

        try
        {
            await device.RequestMtuAsync(256);
        }
        catch
        {
            // Continue with the platform default MTU.
        }

        var spectrumCharacteristic = await FindCharacteristicAsync(
            device,
            SpectrumServiceUuid,
            SpectrumCharacteristicUuid);
        _deviceStatusCharacteristic = await FindCharacteristicAsync(
            device,
            DeviceServiceUuid,
            DeviceStatusCharacteristicUuid);
        _deviceWriteCharacteristic = await FindCharacteristicAsync(
            device,
            DeviceServiceUuid,
            DeviceWriteCharacteristicUuid);
        _sensorStatusCharacteristic = await FindCharacteristicAsync(
            device,
            SensorServiceUuid,
            SensorStatusCharacteristicUuid);
        _sensorWriteCharacteristic = await FindCharacteristicAsync(
            device,
            SensorServiceUuid,
            SensorWriteCharacteristicUuid);
        _deviceInfoCharacteristic = await FindCharacteristicAsync(
            device,
            DeviceInfoServiceUuid,
            DeviceInfoCharacteristicUuid);

        var channelCount = 0;
        channelCount += await ReadAndSubscribeAsync(spectrumCharacteristic);
        channelCount += await ReadAndSubscribeAsync(_deviceStatusCharacteristic);
        channelCount += await ReadAndSubscribeAsync(_sensorStatusCharacteristic);
        channelCount += await ReadAndSubscribeAsync(_deviceInfoCharacteristic);

        SetStatus(
            channelCount == 0
                ? "Connected; no readable channels"
                : $"Receiving data ({channelCount} channels)");
    }

    private async Task<int> ReadAndSubscribeAsync(ICharacteristic? characteristic)
    {
        if (characteristic is null)
        {
            return 0;
        }

        try
        {
            characteristic.ValueUpdated += OnCharacteristicValueUpdated;
            _subscribedCharacteristics.Add(characteristic);
            await ReadCharacteristicAsync(characteristic);

            if (characteristic.CanUpdate)
            {
                await characteristic.StartUpdatesAsync();
            }

            return 1;
        }
        catch
        {
            characteristic.ValueUpdated -= OnCharacteristicValueUpdated;
            _subscribedCharacteristics.Remove(characteristic);
            return 0;
        }
    }

    private static async Task<ICharacteristic?> FindCharacteristicAsync(
        IDevice device,
        Guid serviceUuid,
        Guid characteristicUuid)
    {
        try
        {
            var service = await device.GetServiceAsync(serviceUuid);
            return service is null
                ? null
                : await service.GetCharacteristicAsync(characteristicUuid);
        }
        catch
        {
            return null;
        }
    }

    private async Task ReadCharacteristicAsync(ICharacteristic? characteristic)
    {
        if (characteristic is null || !characteristic.CanRead)
        {
            return;
        }

        var (data, resultCode) = await characteristic.ReadAsync();
        if (resultCode == 0 && data.Length > 0)
        {
            ProcessCharacteristicData(characteristic.Id, data);
        }
    }

    private async Task WritePayloadAsync(ICharacteristic characteristic, string payload)
    {
        EnsureConnected();
        characteristic.WriteType = CharacteristicWriteType.WithResponse;

        var resultCode = await characteristic.WriteAsync(Encoding.UTF8.GetBytes(payload));
        if (resultCode != 0)
        {
            throw new InvalidOperationException(
                $"Bluetooth write failed (code {resultCode}).");
        }
    }

    private void OnCharacteristicValueUpdated(
        object? sender,
        Plugin.BLE.Abstractions.EventArgs.CharacteristicUpdatedEventArgs e)
    {
        var data = e.Characteristic.Value;
        if (data is { Length: > 0 })
        {
            ProcessCharacteristicData(e.Characteristic.Id, data);
        }
    }

    private void ProcessCharacteristicData(Guid characteristicId, byte[] data)
    {
        var text = Encoding.UTF8.GetString(data).Trim('\0', ' ', '\r', '\n');
        if (string.IsNullOrWhiteSpace(text))
        {
            return;
        }

        LatestRawData = text;

        if (characteristicId == SpectrumCharacteristicUuid)
        {
            Spectrum = BleProtocol.ParseSpectrum(text);
            try
            {
                LatestSpectrumSample = SpectrumSample.Parse(text, DateTimeOffset.Now);
                SpectrumError = string.Empty;
            }
            catch (ArgumentException ex)
            {
                LatestSpectrumSample = null;
                SpectrumError = ex.Message;
            }
        }
        else if (characteristicId == DeviceStatusCharacteristicUuid)
        {
            DeviceFields = BleProtocol.ParseFields(text);
        }
        else if (characteristicId == SensorStatusCharacteristicUuid)
        {
            SensorFields = BleProtocol.ParseFields(text);
        }
        else if (characteristicId == DeviceInfoCharacteristicUuid)
        {
            DeviceParameters = BleProtocol.ParseFields(text);
        }

        RaiseChanged();
    }

    private void OnDeviceDiscovered(
        object? sender,
        Plugin.BLE.Abstractions.EventArgs.DeviceEventArgs e)
    {
        if (_targetDevice is not null ||
            !string.Equals(
                e.Device.Name?.Trim(),
                TargetDeviceName,
                StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        _targetDevice = e.Device;
        SetStatus("Device found; connecting...");
        _ = StopScanningIfNeededAsync();
    }

    private void OnDeviceDisconnected(
        object? sender,
        Plugin.BLE.Abstractions.EventArgs.DeviceEventArgs e)
    {
        HandleDisconnectedDevice(e.Device, "Disconnected");
    }

    private void OnDeviceConnectionLost(
        object? sender,
        Plugin.BLE.Abstractions.EventArgs.DeviceErrorEventArgs e)
    {
        HandleDisconnectedDevice(e.Device, "Connection lost");
    }

    private void HandleDisconnectedDevice(IDevice device, string status)
    {
        if (_connectedDevice?.Id != device.Id)
        {
            return;
        }

        _connectedDevice = null;
        LatestSpectrumSample = null;
        SpectrumError = "Disconnected. Reconnect to receive data.";
        _deviceStatusCharacteristic = null;
        _deviceWriteCharacteristic = null;
        _sensorStatusCharacteristic = null;
        _sensorWriteCharacteristic = null;
        _deviceInfoCharacteristic = null;
        _ = StopDataNotificationsAsync();
        SetStatus($"{status}: {GetDeviceLabel(device)}");
    }

    private async Task StopDataNotificationsAsync()
    {
        foreach (var characteristic in _subscribedCharacteristics.ToArray())
        {
            characteristic.ValueUpdated -= OnCharacteristicValueUpdated;

            if (!characteristic.CanUpdate)
            {
                continue;
            }

            try
            {
                await characteristic.StopUpdatesAsync();
            }
            catch
            {
                // The GATT connection may already be gone.
            }
        }

        _subscribedCharacteristics.Clear();
    }

    private async Task<bool> EnsureBluetoothReadyAsync()
    {
        SetStatus("Checking Bluetooth permissions...");

        if (!await EnsureBluetoothPermissionAsync())
        {
            SetStatus("Bluetooth permission denied");
            return false;
        }

        if (_bluetoothLE.State == BluetoothState.Unavailable)
        {
            SetStatus("Bluetooth is unavailable");
            return false;
        }

        if (_bluetoothLE.State != BluetoothState.On)
        {
            SetStatus("Turn on Bluetooth");
            return false;
        }

#if ANDROID
        if (!IsAndroidLocationReady())
        {
            SetStatus("Enable location services to scan");
            return false;
        }
#endif

        return true;
    }

    private static async Task<bool> EnsureBluetoothPermissionAsync()
    {
#if ANDROID
        var status = await Permissions.CheckStatusAsync<BluetoothPermissions>();
        if (status != PermissionStatus.Granted)
        {
            status = await Permissions.RequestAsync<BluetoothPermissions>();
        }

        return status == PermissionStatus.Granted;
#else
        return true;
#endif
    }

    private async Task StopScanningIfNeededAsync()
    {
        if (_adapter.IsScanning)
        {
            await _adapter.StopScanningForDevicesAsync();
        }
    }

    private void EnsureConnected()
    {
        if (!IsConnected)
        {
            throw new InvalidOperationException(
                "Connect a device to apply settings.");
        }
    }

    private ICharacteristic RequireWritableCharacteristic(
        ICharacteristic? characteristic,
        string name)
    {
        EnsureConnected();

        if (characteristic is null || !characteristic.CanWrite)
        {
            throw new InvalidOperationException($"{name} cannot be written.");
        }

        return characteristic;
    }

    private void SetStatus(string status)
    {
        Status = status;
        RaiseChanged();
    }

    private void RaiseChanged()
    {
        Changed?.Invoke(this, EventArgs.Empty);
    }

    private static string GetDeviceLabel(IDevice device)
    {
        return string.IsNullOrWhiteSpace(device.Name) ? device.Id.ToString() : device.Name;
    }

    private static Dictionary<string, double> EmptySpectrum()
    {
        return BleProtocol.SpectrumChannels.ToDictionary(channel => channel, _ => 0d);
    }

#if ANDROID
    private static bool IsAndroidLocationReady()
    {
        if (Build.VERSION.SdkInt >= BuildVersionCodes.S)
        {
            return true;
        }

        var context = Android.App.Application.Context;
        var locationManager = context.GetSystemService(Context.LocationService) as LocationManager;
        if (locationManager is null)
        {
            return false;
        }

        if (Build.VERSION.SdkInt >= BuildVersionCodes.P)
        {
            return locationManager.IsLocationEnabled;
        }

        return locationManager.IsProviderEnabled(LocationManager.GpsProvider)
            || locationManager.IsProviderEnabled(LocationManager.NetworkProvider);
    }
#endif
}

#if ANDROID
internal sealed class BluetoothPermissions : Permissions.BasePlatformPermission
{
    public override (string androidPermission, bool isRuntime)[] RequiredPermissions =>
        Build.VERSION.SdkInt >= BuildVersionCodes.S
            ? new[]
            {
                (Manifest.Permission.BluetoothScan, true),
                (Manifest.Permission.BluetoothConnect, true)
            }
            : new[]
            {
                (Manifest.Permission.AccessCoarseLocation, true),
                (Manifest.Permission.AccessFineLocation, true)
            };
}
#endif
