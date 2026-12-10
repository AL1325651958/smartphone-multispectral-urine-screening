using APP7341.Models;

namespace APP7341.Records;

public enum SpectrumUploadStatus
{
    Pending,
    Uploaded,
    Failed
}

public sealed record SpectrumRecord(
    Guid Id,
    string Number,
    double? Temperature,
    string? Remark,
    DateTimeOffset SavedAt,
    Dictionary<string, double> Spectrum,
    string RawData,
    Dictionary<string, string> DeviceParameters,
    SpectrumUploadStatus UploadStatus,
    string? UploadError,
    SpectrumPrediction? Prediction = null);
