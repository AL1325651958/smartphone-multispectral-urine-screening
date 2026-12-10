namespace APP7341.Records;

public interface ISpectrumPublisher
{
    Task PublishAsync(
        SpectrumRecord record,
        CancellationToken cancellationToken = default);
}
