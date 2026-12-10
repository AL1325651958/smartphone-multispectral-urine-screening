using APP7341.Records;

namespace APP7341.Tests;

public sealed class SpectrumRecordServiceTests
{
    [Fact]
    public async Task SaveAsync_MarksRecordUploadedAfterPublish()
    {
        var store = new MemoryStore();
        var publisher = new StubPublisher();
        var service = new SpectrumRecordService(store, publisher);

        var result = await service.SaveAsync(CreateRecord());

        Assert.Equal(SpectrumUploadStatus.Uploaded, result.UploadStatus);
        Assert.Equal(2, store.Saved.Count);
        Assert.Equal(SpectrumUploadStatus.Pending, store.Saved[0].UploadStatus);
        Assert.Equal(SpectrumUploadStatus.Uploaded, store.Saved[1].UploadStatus);
        Assert.Single(publisher.Published);
    }

    [Fact]
    public async Task SaveAsync_KeepsLocalRecordAndMarksFailureWhenPublishThrows()
    {
        var store = new MemoryStore();
        var publisher = new StubPublisher(new InvalidOperationException("连接失败"));
        var service = new SpectrumRecordService(store, publisher);

        var result = await service.SaveAsync(CreateRecord());

        Assert.Equal(SpectrumUploadStatus.Failed, result.UploadStatus);
        Assert.Contains("连接失败", result.UploadError);
        Assert.Equal(2, store.Saved.Count);
        Assert.Equal(SpectrumUploadStatus.Pending, store.Saved[0].UploadStatus);
        Assert.Equal(SpectrumUploadStatus.Failed, store.Saved[1].UploadStatus);
    }

    private static SpectrumRecord CreateRecord()
    {
        return new SpectrumRecord(
            Guid.NewGuid(),
            "N-001",
            null,
            null,
            DateTimeOffset.UtcNow,
            new Dictionary<string, double> { ["F1"] = 1 },
            "raw",
            new Dictionary<string, string> { ["gain"] = "64" },
            SpectrumUploadStatus.Pending,
            null);
    }

    private sealed class MemoryStore : ISpectrumRecordStore
    {
        public List<SpectrumRecord> Saved { get; } = [];

        public Task<IReadOnlyList<SpectrumRecord>> GetAllAsync(
            CancellationToken cancellationToken = default)
        {
            return Task.FromResult<IReadOnlyList<SpectrumRecord>>(Saved);
        }

        public Task UpsertAsync(
            SpectrumRecord record,
            CancellationToken cancellationToken = default)
        {
            Saved.Add(record);
            return Task.CompletedTask;
        }

        public Task DeleteAsync(
            Guid id,
            CancellationToken cancellationToken = default)
        {
            Saved.RemoveAll(record => record.Id == id);
            return Task.CompletedTask;
        }
    }

    private sealed class StubPublisher(Exception? exception = null) : ISpectrumPublisher
    {
        public List<SpectrumRecord> Published { get; } = [];

        public Task PublishAsync(
            SpectrumRecord record,
            CancellationToken cancellationToken = default)
        {
            Published.Add(record);
            return exception is null
                ? Task.CompletedTask
                : Task.FromException(exception);
        }
    }
}
