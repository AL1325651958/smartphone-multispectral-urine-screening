using System.Text.Json;

namespace APP7341.Records;

public sealed class SpectrumRecordStore(string filePath) : ISpectrumRecordStore
{
    private readonly string _filePath = filePath;
    private readonly SemaphoreSlim _fileLock = new(1, 1);

    public async Task<IReadOnlyList<SpectrumRecord>> GetAllAsync(
        CancellationToken cancellationToken = default)
    {
        await _fileLock.WaitAsync(cancellationToken);
        try
        {
            var records = await ReadAllCoreAsync(cancellationToken);
            return records
                .OrderByDescending(record => record.SavedAt)
                .ToArray();
        }
        finally
        {
            _fileLock.Release();
        }
    }

    public async Task UpsertAsync(
        SpectrumRecord record,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(record);

        await _fileLock.WaitAsync(cancellationToken);
        try
        {
            var records = await ReadAllCoreAsync(cancellationToken);
            var existingIndex = records.FindIndex(item => item.Id == record.Id);
            if (existingIndex >= 0)
            {
                records[existingIndex] = record;
            }
            else
            {
                records.Add(record);
            }

            await WriteAllCoreAsync(records, cancellationToken);
        }
        finally
        {
            _fileLock.Release();
        }
    }

    public async Task DeleteAsync(
        Guid id,
        CancellationToken cancellationToken = default)
    {
        await _fileLock.WaitAsync(cancellationToken);
        try
        {
            var records = await ReadAllCoreAsync(cancellationToken);
            if (records.RemoveAll(record => record.Id == id) > 0)
            {
                await WriteAllCoreAsync(records, cancellationToken);
            }
        }
        finally
        {
            _fileLock.Release();
        }
    }

    private async Task<List<SpectrumRecord>> ReadAllCoreAsync(
        CancellationToken cancellationToken)
    {
        if (!File.Exists(_filePath))
        {
            return [];
        }

        try
        {
            await using var stream = File.OpenRead(_filePath);
            return await JsonSerializer.DeserializeAsync<List<SpectrumRecord>>(
                       stream,
                       SpectrumRecordJson.StorageOptions,
                       cancellationToken) ??
                   [];
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException("The local record file is damaged.", ex);
        }
    }

    private async Task WriteAllCoreAsync(
        List<SpectrumRecord> records,
        CancellationToken cancellationToken)
    {
        var directory = Path.GetDirectoryName(_filePath);
        if (!string.IsNullOrWhiteSpace(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var temporaryPath = $"{_filePath}.{Guid.NewGuid():N}.tmp";
        try
        {
            await using (var stream = File.Create(temporaryPath))
            {
                await JsonSerializer.SerializeAsync(
                    stream,
                    records,
                    SpectrumRecordJson.StorageOptions,
                    cancellationToken);
                await stream.FlushAsync(cancellationToken);
            }

            File.Move(temporaryPath, _filePath, true);
        }
        finally
        {
            if (File.Exists(temporaryPath))
            {
                File.Delete(temporaryPath);
            }
        }
    }
}
