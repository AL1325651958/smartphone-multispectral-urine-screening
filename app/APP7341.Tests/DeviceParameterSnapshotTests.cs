using APP7341.Ble;

namespace APP7341.Tests;

public sealed class DeviceParameterSnapshotTests
{
    [Fact]
    public void Build_PrefersDeviceParametersAndFillsMissingValuesFromStatusFields()
    {
        var deviceParameters = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["wifi_ssid"] = "primary-wifi",
            ["gain"] = "64"
        };
        var deviceFields = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["wifi"] = "fallback-wifi",
            ["mqtt"] = "124.222.92.233",
            ["port"] = "1883",
            ["topic"] = "NANJ"
        };
        var sensorFields = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["gain"] = "128",
            ["fill_light_enable"] = "1",
            ["fill_light_brightness"] = "25"
        };

        var snapshot = DeviceParameterSnapshot.Build(
            deviceParameters,
            deviceFields,
            sensorFields);

        Assert.Equal("primary-wifi", snapshot["wifi_ssid"]);
        Assert.Equal("64", snapshot["gain"]);
        Assert.Equal("124.222.92.233", snapshot["mqtt_host"]);
        Assert.Equal("1883", snapshot["mqtt_port"]);
        Assert.Equal("NANJ", snapshot["mqtt_topic"]);
        Assert.Equal("1", snapshot["fill_light_enable"]);
        Assert.Equal("25", snapshot["fill_light_brightness"]);
    }
}
