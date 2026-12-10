namespace APP7341.Records;

public interface ISpectrumRecordStore
{
    Task<IReadOnlyList<SpectrumRecord>> GetAllAsync(
        CancellationToken cancellationToken = default);

    Task UpsertAsync(
        SpectrumRecord record,
        CancellationToken cancellationToken = default);

    Task DeleteAsync(
        Guid id,
        CancellationToken cancellationToken = default);
}
