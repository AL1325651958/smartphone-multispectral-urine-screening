using System.Text.Json;
using System.Text.Json.Serialization;

namespace APP7341.Records;

public static class SpectrumRecordJson
{
    public static readonly JsonSerializerOptions StorageOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) }
    };

    public static string SerializeForMqtt(SpectrumRecord record)
    {
        ArgumentNullException.ThrowIfNull(record);

        var message = new
        {
            id = record.Id,
            number = record.Number,
            temperature = record.Temperature,
            remark = record.Remark,
            savedAt = record.SavedAt.ToString("yyyy-MM-dd'T'HH:mm:sszzz"),
            spectrum = record.Spectrum,
            rawData = record.RawData,
            deviceParameters = record.DeviceParameters,
            prediction = record.Prediction is null
                ? null
                : new
                {
                    modelId = record.Prediction.ModelId,
                    score = record.Prediction.Score,
                    threshold = record.Prediction.Threshold,
                    isAboveThreshold = record.Prediction.IsAboveThreshold,
                    label = record.Prediction.Label
                }
        };

        return JsonSerializer.Serialize(message);
    }
}
