using APP7341.Records;

namespace APP7341.Tests;

public sealed class SpectrumRecordStoreTests : IDisposable
{
    private readonly string _directory = Path.Combine(
        Path.GetTempPath(),
        $"APP7341-{Guid.NewGuid():N}");

    [Fact]
    public async Task UpsertAsync_PersistsRecordsAndReturnsNewestFirst()
    {
        var store = new SpectrumRecordStore(Path.Combine(_directory, "records.json"));
        var older = CreateRecord(
            Guid.Parse("11111111-1111-1111-1111-111111111111"),
            "旧记录",
            new DateTimeOffset(2026, 6, 13, 8, 0, 0, TimeSpan.Zero));
        var newer = CreateRecord(
            Guid.Parse("22222222-2222-2222-2222-222222222222"),
            "新记录",
            new DateTimeOffset(2026, 6, 13, 9, 0, 0, TimeSpan.Zero));

        await store.UpsertAsync(older);
        await store.UpsertAsync(newer);

        var reloadedStore = new SpectrumRecordStore(Path.Combine(_directory, "records.json"));
        var records = await reloadedStore.GetAllAsync();

        Assert.Equal(["新记录", "旧记录"], records.Select(item => item.Number));
        Assert.Equal(9d, records[0].Spectrum["IR"]);
    }

    [Fact]
    public async Task UpsertAsync_ReplacesMatchingRecordInsteadOfDuplicating()
    {
        var path = Path.Combine(_directory, "records.json");
        var store = new SpectrumRecordStore(path);
        var record = CreateRecord(Guid.NewGuid(), "A", DateTimeOffset.UtcNow);

        await store.UpsertAsync(record);
        await store.UpsertAsync(record with { UploadStatus = SpectrumUploadStatus.Uploaded });

        var records = await store.GetAllAsync();

        Assert.Single(records);
        Assert.Equal(SpectrumUploadStatus.Uploaded, records[0].UploadStatus);
    }

    [Fact]
    public async Task DeleteAsync_RemovesOnlyMatchingRecord()
    {
        var store = new SpectrumRecordStore(Path.Combine(_directory, "records.json"));
        var first = CreateRecord(Guid.NewGuid(), "保留", DateTimeOffset.UtcNow);
        var second = CreateRecord(Guid.NewGuid(), "删除", DateTimeOffset.UtcNow.AddMinutes(1));
        await store.UpsertAsync(first);
        await store.UpsertAsync(second);

        await store.DeleteAsync(second.Id);

        var records = await store.GetAllAsync();
        var remaining = Assert.Single(records);
        Assert.Equal(first.Id, remaining.Id);
    }

    [Fact]
    public async Task DeleteAsync_MissingIdKeepsExistingRecords()
    {
        var store = new SpectrumRecordStore(Path.Combine(_directory, "records.json"));
        var record = CreateRecord(Guid.NewGuid(), "保留", DateTimeOffset.UtcNow);
        await store.UpsertAsync(record);

        await store.DeleteAsync(Guid.NewGuid());

        Assert.Single(await store.GetAllAsync());
    }

    public void Dispose()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, true);
        }
    }

    private static SpectrumRecord CreateRecord(Guid id, string number, DateTimeOffset savedAt)
    {
        return new SpectrumRecord(
            id,
            number,
            23.5,
            "备注",
            savedAt,
            new Dictionary<string, double>
            {
                ["F1"] = 1,
                ["F2"] = 2,
                ["F3"] = 3,
                ["F4"] = 4,
                ["F5"] = 5,
                ["F6"] = 6,
                ["F7"] = 7,
                ["F8"] = 8,
                ["IR"] = 9
            },
            "raw",
            new Dictionary<string, string> { ["gain"] = "64" },
            SpectrumUploadStatus.Pending,
            null);
    }
}
