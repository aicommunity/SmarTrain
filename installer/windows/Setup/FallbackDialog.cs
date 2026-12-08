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
            ClientSize = new Size(520, 190);
            var message = new Label { Left = 16, Top = 14, Width = 488, Height = 72,
                Text = reason + "\n\nУкажите папку с частями Full-комплекта (файлы *.bin или каталог parts)." };
            var folder = new TextBox { Left = 16, Top = 96, Width = 380, Text = session.Options.Source ?? "" };
            var browse = new Button { Left = 404, Top = 94, Width = 100, Text = "Обзор…" };
            var use = new Button { Left = 292, Top = 142, Width = 100, Text = "Повторить", DialogResult = DialogResult.OK };
            var cancel = new Button { Left = 404, Top = 142, Width = 100, Text = "Отмена", DialogResult = DialogResult.Cancel };
            browse.Click += (sender, args) =>
            {
                using (var dialog = new FolderBrowserDialog { SelectedPath = Directory.Exists(folder.Text) ? folder.Text : "" })
                    if (dialog.ShowDialog(this) == DialogResult.OK) folder.Text = dialog.SelectedPath;
            };
            use.Click += (sender, args) =>
            {
                if (!Directory.Exists(folder.Text))
                {
                    MessageBox.Show(this, "Выберите существующую папку с Full-комплектом.", Text,
                        MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    DialogResult = DialogResult.None;
                    return;
                }
                SourceDirectory = Path.GetFullPath(folder.Text);
            };
            Controls.AddRange(new Control[] { message, folder, browse, use, cancel });
            AcceptButton = use;
            CancelButton = cancel;
        }
    }
}
