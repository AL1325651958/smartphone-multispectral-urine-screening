using APP7341.Ble;
using Microsoft.Maui.Graphics;

namespace APP7341.Charts;

public sealed class SpectrumChartDrawable : IDrawable
{
    private static readonly Color[] BarColors =
    {
        Color.FromArgb("#5B5FEF"),
        Color.FromArgb("#3B82F6"),
        Color.FromArgb("#06B6D4"),
        Color.FromArgb("#10B981"),
        Color.FromArgb("#84CC16"),
        Color.FromArgb("#F59E0B"),
        Color.FromArgb("#F97316"),
        Color.FromArgb("#EF4444"),
        Color.FromArgb("#64748B")
    };

    private double[] _values = new double[9];

    public void SetValues(IReadOnlyDictionary<string, double> spectrum)
    {
        _values = SpectrumChartMath.OrderedValues(spectrum);
    }

    public void Draw(ICanvas canvas, RectF dirtyRect)
    {
        canvas.SaveState();
        canvas.FillColor = Colors.White;
        canvas.FillRectangle(dirtyRect);

        var chartLeft = dirtyRect.Left + 8f;
        var chartTop = dirtyRect.Top + 28f;
        var chartRight = dirtyRect.Right - 10f;
        var chartBottom = dirtyRect.Bottom - 38f;
        var chartWidth = Math.Max(1f, chartRight - chartLeft);
        var chartHeight = Math.Max(1f, chartBottom - chartTop);

        DrawGrid(canvas, chartLeft, chartTop, chartRight, chartBottom, chartHeight);

        var normalized = SpectrumChartMath.Normalize(_values);
        var slotWidth = chartWidth / BleProtocol.SpectrumChannels.Length;
        var barWidth = Math.Max(8f, slotWidth * 0.58f);

        for (var index = 0; index < BleProtocol.SpectrumChannels.Length; index++)
        {
            var centerX = chartLeft + (slotWidth * index) + (slotWidth / 2f);
            var height = (float)(normalized[index] * chartHeight);
            var barRect = new RectF(
                centerX - (barWidth / 2f),
                chartBottom - height,
                barWidth,
                height);

            canvas.FillColor = BarColors[index];
            canvas.FillRoundedRectangle(barRect, 5f);

            canvas.FontColor = Color.FromArgb("#0F172A");
            canvas.FontSize = 12f;
            canvas.DrawString(
                FormatValue(_values[index]),
                centerX - (slotWidth / 2f),
                Math.Max(chartTop - 20f, barRect.Top - 18f),
                slotWidth,
                16f,
                HorizontalAlignment.Center,
                VerticalAlignment.Center);

            canvas.FontColor = Color.FromArgb("#475569");
            canvas.FontSize = 12f;
            canvas.DrawString(
                BleProtocol.SpectrumChannels[index],
                centerX - (slotWidth / 2f),
                chartBottom + 7f,
                slotWidth,
                20f,
                HorizontalAlignment.Center,
                VerticalAlignment.Center);
        }

        canvas.RestoreState();
    }

    private static void DrawGrid(
        ICanvas canvas,
        float left,
        float top,
        float right,
        float bottom,
        float height)
    {
        canvas.StrokeColor = Color.FromArgb("#CBD5E1");
        canvas.StrokeSize = 1f;

        for (var line = 0; line <= 4; line++)
        {
            var y = top + (height * line / 4f);
            canvas.DrawLine(left, y, right, y);
        }

        canvas.StrokeColor = Color.FromArgb("#64748B");
        canvas.DrawLine(left, top, left, bottom);
        canvas.DrawLine(left, bottom, right, bottom);
    }

    private static string FormatValue(double value)
    {
        return value.ToString(value >= 1000d ? "0.#" : "0.##");
    }
}
