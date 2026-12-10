namespace APP7341.Records;

public sealed class SpectrumRecordService(
    ISpectrumRecordStore store,
    ISpectrumPublisher publisher)
{
    public async Task<SpectrumRecord> SaveAsync(
        SpectrumRecord record,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(record);

        var pendingRecord = record with
        {
            UploadStatus = SpectrumUploadStatus.Pending,
            UploadError = null
        };
        await store.UpsertAsync(pendingRecord, cancellationToken);

        SpectrumRecord finalRecord;
        try
        {
            await publisher.PublishAsync(pendingRecord, cancellationToken);
            finalRecord = pendingRecord with
            {
                UploadStatus = SpectrumUploadStatus.Uploaded,
                UploadError = null
            };
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            finalRecord = pendingRecord with
            {
                UploadStatus = SpectrumUploadStatus.Failed,
                UploadError = ex.Message
            };
        }

        await store.UpsertAsync(finalRecord, cancellationToken);
        return finalRecord;
    }
}
