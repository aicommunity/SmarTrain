using System;
using System.Drawing;
using System.IO;
using System.Windows.Forms;

namespace SmarTrain.Setup
{
    /// <summary>Choose a locally available Full sidecar bundle after a Lite download failure.</summary>
    internal sealed class FallbackDialog : Form
    {
        public string SourceDirectory;

        public FallbackDialog(Session session, string reason)
        {
            SuspendLayout();
            Text = "Источник установочных файлов";
            Font = new Font("Segoe UI", 9f);
            FormBorderStyle = FormBorderStyle.Sizable;
            StartPosition = FormStartPosition.CenterParent;
            MinimizeBox = MaximizeBox = false;
            AutoScaleDimensions = new SizeF(96f, 96f);
            AutoScaleMode = AutoScaleMode.Dpi;
            ClientSize = new Size(600, 330);
            MinimumSize = new Size(420, 280);
            var message = new TextBox { Dock = DockStyle.Fill, MinimumSize = new Size(0, 80),
                Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical,
                Text = reason + "\r\n\r\nВыберите папку с установочными файлами или нужный файл.\r\n"
                    + "Файлы проверяются по SHA-256 комплекта. Другой выпуск EXE не заменяет закреплённый файл." };
            var folder = new TextBox { Dock = DockStyle.Top, Text = session.Options.Source ?? "" };
            var browse = new Button { AutoSize = true, MinimumSize = new Size(110, 30), Text = "Папка…" };
            var file = new Button { AutoSize = true, MinimumSize = new Size(110, 30), Text = "Файл…" };
            var use = new Button { AutoSize = true, MinimumSize = new Size(112, 30), Text = "Повторить", DialogResult = DialogResult.OK };
            var cancel = new Button { AutoSize = true, MinimumSize = new Size(112, 30), Text = "Отмена", DialogResult = DialogResult.Cancel };
            file.Click += (sender, args) =>
            {
                using (var dialog = new OpenFileDialog { Filter = "Установочные файлы|*.exe;*.whl;*.bin;*.zip;*.gz|Все файлы|*.*",
                    InitialDirectory = Directory.Exists(folder.Text) ? folder.Text : "", CheckFileExists = true })
                    if (dialog.ShowDialog(this) == DialogResult.OK) folder.Text = Path.GetDirectoryName(dialog.FileName);
            };
            browse.Click += (sender, args) =>
            {
                using (var dialog = new FolderBrowserDialog { SelectedPath = Directory.Exists(folder.Text) ? folder.Text : "" })
                    if (dialog.ShowDialog(this) == DialogResult.OK) folder.Text = dialog.SelectedPath;
            };
            use.Click += (sender, args) =>
            {
                if (!Directory.Exists(folder.Text))
                {
                    MessageBox.Show(this, "Выберите существующую папку с установочными файлами.", Text,
                        MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    DialogResult = DialogResult.None;
                    return;
                }
                SourceDirectory = Path.GetFullPath(folder.Text);
            };
            var layout = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 4, Padding = new Padding(12) };
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            for (int i = 0; i < 3; i++) layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            var sources = new FlowLayoutPanel { Dock = DockStyle.Fill, AutoSize = true, WrapContents = false };
            sources.Controls.AddRange(new Control[] { browse, file });
            var actions = new FlowLayoutPanel { Dock = DockStyle.Fill, AutoSize = true,
                FlowDirection = FlowDirection.RightToLeft, WrapContents = true };
            actions.Controls.AddRange(new Control[] { cancel, use });
            layout.Controls.Add(message, 0, 0);
            layout.Controls.Add(folder, 0, 1);
            layout.Controls.Add(sources, 0, 2);
            layout.Controls.Add(actions, 0, 3);
            Controls.Add(layout);
            AcceptButton = use;
            CancelButton = cancel;
            Shown += (sender, args) => { FitWorkingArea(); message.SelectionLength = 0; folder.Focus(); };
            DpiChanged += (sender, args) => BeginInvoke((Action)FitWorkingArea);
            ResumeLayout(true);
        }
        void FitWorkingArea()
        {
            var area = Screen.FromHandle(Handle).WorkingArea;
            int margin = (int)Math.Round(DeviceDpi / 96f * 12);
            int width = Math.Max(240, area.Width - margin * 2);
            int height = Math.Max(200, area.Height - margin * 2);
            MinimumSize = new Size(Math.Min((int)(420 * DeviceDpi / 96f), width), Math.Min((int)(220 * DeviceDpi / 96f), height));
            Size = new Size(Math.Min(Width, width), Math.Min(Height, height));
            Left = Math.Max(area.Left + margin, Math.Min(Left, area.Right - Width - margin));
            Top = Math.Max(area.Top + margin, Math.Min(Top, area.Bottom - Height - margin));
        }
    }
}
