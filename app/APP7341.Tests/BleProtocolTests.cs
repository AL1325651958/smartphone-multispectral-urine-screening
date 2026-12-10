using APP7341.Ble;

namespace APP7341.Tests;

public sealed class BleProtocolTests
{
    [Fact]
    public void ParseFields_AcceptsCommaSemicolonAndLineBreakSeparators()
    {
        var fields = BleProtocol.ParseFields("wifi=Lab;mqtt=10.0.0.2,port=1883\ntopic=data");

        Assert.Equal("Lab", fields["wifi"]);
        Assert.Equal("10.0.0.2", fields["mqtt"]);
        Assert.Equal("1883", fields["port"]);
        Assert.Equal("data", fields["topic"]);
    }

    [Fact]
    public void ParseSpectrum_ReturnsChannelsInProtocolOrder()
    {
        var spectrum = BleProtocol.ParseSpectrum(
            "F1=1,F2=2,F3=3,F4=4,F5=5,F6=6,F7=7,F8=8,IR=9");

        Assert.Equal(BleProtocol.SpectrumChannels, spectrum.Keys);
        Assert.Equal(9d, spectrum["IR"]);
    }

    [Fact]
    public void BuildDeviceConfiguration_UsesExpectedWireKeys()
    {
        var payload = BleProtocol.BuildDeviceConfiguration(
            new DeviceConfiguration("Lab", "secret", "10.0.0.2", 1883, "user", "pass", "spectrum/data"));

        Assert.Equal(
            "wifi_ssid=Lab;wifi_pass=secret;mqtt_host=10.0.0.2;mqtt_port=1883;mqtt_user=user;mqtt_pass=pass;mqtt_topic=spectrum/data",
            payload);
    }

    [Fact]
    public void BuildDeviceConfiguration_RejectsProtocolDelimiters()
    {
        var configuration = new DeviceConfiguration(
            "Lab;wifi_pass=hijacked",
            "",
            "",
            1883,
            "",
            "",
            "");

        Assert.Throws<ArgumentException>(
            () => BleProtocol.BuildDeviceConfiguration(configuration));
    }

    [Fact]
    public void BuildDeviceConfiguration_OmitsFieldsThatCannotBeReadBack()
    {
        var payload = BleProtocol.BuildDeviceConfiguration(
            new DeviceConfiguration("Lab", "", "10.0.0.2", 1883, "", "", "data"));

        Assert.DoesNotContain("wifi_pass", payload);
        Assert.DoesNotContain("mqtt_pass", payload);
        Assert.DoesNotContain("mqtt_user", payload);
    }

    [Fact]
    public void BuildSensorConfiguration_UsesInvariantValues()
    {
        var payload = BleProtocol.BuildSensorConfiguration(
            new SensorConfiguration(100, 999, "0.5", 20, true, true, 25));

        Assert.Equal(
            "atime=100;astep=999;gain=0.5;sensor_led_current=20;sensor_led_enable=1;fill_light_enable=1;fill_light_brightness=25",
            payload);
    }

    [Fact]
    public void BuildSensorConfiguration_RejectsUnknownGain()
    {
        var configuration = new SensorConfiguration(100, 999, "3", 20, false, true, 25);

        Assert.Throws<ArgumentOutOfRangeException>(
            () => BleProtocol.BuildSensorConfiguration(configuration));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(101)]
    public void BuildSensorConfiguration_RejectsInvalidFillLightBrightness(int brightness)
    {
        var configuration = new SensorConfiguration(
            100,
            999,
            "8",
            20,
            false,
            true,
            brightness);

        Assert.Throws<ArgumentOutOfRangeException>(
            () => BleProtocol.BuildSensorConfiguration(configuration));
    }
}
