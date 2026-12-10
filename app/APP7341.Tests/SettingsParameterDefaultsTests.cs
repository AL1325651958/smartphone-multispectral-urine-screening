using APP7341.Ble;

namespace APP7341.Tests;

public sealed class SettingsParameterDefaultsTests
{
    [Fact]
    public void GetValue_PrefersCompleteDeviceParameters()
    {
        var parameters = new Dictionary<string, string>
        {
            ["mqtt_host"] = "124.222.92.233"
        };
        var fallback = new Dictionary<string, string>
        {
            ["mqtt"] = "192.168.1.10"
        };

        var value = SettingsParameterDefaults.GetValue(
            parameters,
            fallback,
            "mqtt_host",
            "mqtt",
            "localhost");

        Assert.Equal("124.222.92.233", value);
    }

    [Fact]
    public void GetValue_FallsBackToLegacyStatusFields()
    {
        var value = SettingsParameterDefaults.GetValue(
            new Dictionary<string, string>(),
            new Dictionary<string, string> { ["topic"] = "NANJ" },
            "mqtt_topic",
            "topic",
            "spectrometer/data");

        Assert.Equal("NANJ", value);
    }

    [Fact]
    public void IsEnabled_AcceptsOneAndBooleanText()
    {
        Assert.True(SettingsParameterDefaults.IsEnabled("1"));
        Assert.True(SettingsParameterDefaults.IsEnabled("true"));
        Assert.False(SettingsParameterDefaults.IsEnabled("0"));
    }
}
