using MQTTnet;
using MQTTnet.Protocol;

namespace APP7341.Records;

public sealed class MqttSpectrumPublisher : ISpectrumPublisher
{
    private const string Host = "124.222.92.233";
    private const int Port = 1883;
    private const string Topic = "NANJ";
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(8);

    public async Task PublishAsync(
        SpectrumRecord record,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(record);

        using var timeoutSource = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken);
        timeoutSource.CancelAfter(Timeout);

        var factory = new MqttClientFactory();
        using var client = factory.CreateMqttClient();
        var options = new MqttClientOptionsBuilder()
            .WithClientId($"APP7341-{Guid.NewGuid():N}")
            .WithTcpServer(Host, Port)
            .WithCleanSession()
            .Build();

        var message = new MqttApplicationMessageBuilder()
            .WithTopic(Topic)
            .WithPayload(SpectrumRecordJson.SerializeForMqtt(record))
            .WithQualityOfServiceLevel(MqttQualityOfServiceLevel.AtLeastOnce)
            .WithRetainFlag(false)
            .Build();

        try
        {
            await client.ConnectAsync(options, timeoutSource.Token);
            await client.PublishAsync(message, timeoutSource.Token);
        }
        finally
        {
            if (client.IsConnected)
            {
                await client.DisconnectAsync(
                    new MqttClientDisconnectOptionsBuilder().Build(),
                    CancellationToken.None);
            }
        }
    }
}
