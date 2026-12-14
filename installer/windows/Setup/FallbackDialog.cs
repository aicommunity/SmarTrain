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
            Text = "Источник установочных файлов";
            Font = new Font("Segoe UI", 9f);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            StartPosition = FormStartPosition.CenterParent;
            MinimizeBox = MaximizeBox = false;
            AutoScaleDimensions = new SizeF(96f, 96f);
            AutoScaleMode = AutoScaleMode.Dpi;
            ClientSize = new Size(600, 330);
            var message = new TextBox { Left = 16, Top = 14, Width = 568, Height = 190,
                Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical,
                Text = reason + "\r\n\r\nВыберите папку с установочными файлами или нужный файл.\r\n"
                    + "Файлы проверяются по SHA-256 комплекта. Другой выпуск EXE не заменяет закреплённый файл." };
            var folder = new TextBox { Left = 16, Top = 216, Width = 568, Text = session.Options.Source ?? "" };
            var browse = new Button { Left = 16, Top = 252, Width = 110, Height = 30, Text = "Папка…" };
            var file = new Button { Left = 134, Top = 252, Width = 110, Height = 30, Text = "Файл…" };
            var use = new Button { Left = 350, Top = 286, Width = 112, Height = 30, Text = "Повторить", DialogResult = DialogResult.OK };
            var cancel = new Button { Left = 472, Top = 286, Width = 112, Height = 30, Text = "Отмена", DialogResult = DialogResult.Cancel };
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
            Controls.AddRange(new Control[] { message, folder, browse, file, use, cancel });
            AcceptButton = use;
            CancelButton = cancel;
        }
    }
}
