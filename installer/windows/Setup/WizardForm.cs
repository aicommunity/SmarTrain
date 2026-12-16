using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace SmarTrain.Setup
{
    /// <summary>
    /// Мастер установки: о программе → проверка компьютера → выбор Python → папки и ярлыки → установка → готово.
    /// В режиме /passive (повторный запуск с правами администратора) сразу идёт установка.
    ///
    /// WinForms scales existing controls once; dynamically created pages use the current DeviceDpi.
    /// </summary>
    internal sealed class WizardForm : Form
    {
        const int PageWelcomeIndex = 0;
        const int PageAnalysisIndex = 1;
        const int PageActionIndex = 2;
        const int PageModeIndex = 3;
        const int PageFoldersIndex = 4;
        const int PageInstallIndex = 5;
        const int PageDoneIndex = 6;

        readonly Session s;
        bool initialized;
        float scale { get { return initialized ? DeviceDpi / 96f : 1f; } }
        readonly Label header, subHeader;
        readonly Panel body;
        readonly Button back, next, cancel;
        int page;
        public int ExitCode = ExitCodes.Cancelled;
        CancellationTokenSource cts;
        bool busy;

        RadioButton rbOwn, rbExisting;
        RadioButton rbActionInstall, rbActionRepair, rbActionModify, rbActionUninstall;
        ComboBox cbPython;
        TextBox tbDir, tbUser;
        CheckBox chkAllUsers, chkDesktopMain, chkDesktopLearn, chkLaunch;
        RadioButton resetProgress;
        RadioButton rbCpu, rbCuda;
        ProgressBar bar;
        Label stage;
        TextBox logBox;
        InstallPlan plan;

        static readonly Font BaseFont = new Font("Segoe UI", 9f);

        int D(int px) { return (int)Math.Round(px * scale); }

        int BodyWidth { get { return body.ClientSize.Width - body.Padding.Horizontal; } }
        int BodyHeight { get { return body.ClientSize.Height - body.Padding.Vertical; } }

        public WizardForm(Session session)
        {
            s = session;
            SuspendLayout();
            AutoScaleDimensions = new SizeF(96f, 96f);
            AutoScaleMode = AutoScaleMode.Dpi;
            Text = Program.Title + " " + BuildVersion.Text + (s.IsLite ? " (lite)" : "");
            Font = BaseFont;
            ClientSize = new Size(D(680), D(500));
            FormBorderStyle = FormBorderStyle.Sizable;
            MaximizeBox = true;
            MinimumSize = new Size(480, 360);
            StartPosition = FormStartPosition.CenterScreen;
            using (var ico = Assembly.GetExecutingAssembly().GetManifestResourceStream("app.ico"))
                if (ico != null) Icon = new Icon(ico);

            var headerFont = new Font("Segoe UI", 13f, FontStyle.Bold);
            header = new Label { Dock = DockStyle.Fill, AutoSize = true, Font = headerFont, Margin = new Padding(0, 0, 0, 4) };
            subHeader = new Label { Dock = DockStyle.Fill, AutoSize = true, ForeColor = Color.DimGray, Margin = Padding.Empty };
            var top = new TableLayoutPanel { Dock = DockStyle.Top, AutoSize = true, ColumnCount = 1,
                Padding = new Padding(16, 10, 16, 10), BackColor = Color.White };
            top.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            top.Controls.Add(header, 0, 0);
            top.Controls.Add(subHeader, 0, 1);
            var line = new Label { Dock = DockStyle.Top, Height = 1, BackColor = Color.Silver };

            var bottom = new FlowLayoutPanel { Dock = DockStyle.Bottom, AutoSize = true,
                AutoSizeMode = AutoSizeMode.GrowAndShrink, FlowDirection = FlowDirection.RightToLeft,
                WrapContents = true, Padding = new Padding(8) };
            back = new Button { Text = "< Назад", TabIndex = 0, AutoSize = true, MinimumSize = new Size(100, 30) };
            next = new Button { Text = "Далее >", TabIndex = 1, AutoSize = true, MinimumSize = new Size(116, 30) };
            cancel = new Button { Text = "Отмена", TabIndex = 2, AutoSize = true, MinimumSize = new Size(100, 30) };
            bottom.Controls.AddRange(new Control[] { cancel, next, back });
            back.Click += (o, e) => Show(page - 1);
            next.Click += (o, e) => Next();
            cancel.Click += (o, e) => Close();
            AcceptButton = next;

            body = new Panel { Dock = DockStyle.Fill, AutoScroll = true, Padding = new Padding(D(20), D(14), D(20), D(8)) };
            Controls.Add(body);
            Controls.Add(bottom);
            Controls.Add(line);
            Controls.Add(top);
            FormClosing += OnClosing;
            Shown += (o, e) => { initialized = true; FitWorkingArea(); Show(s.Options.Passive ? PageInstallIndex : PageWelcomeIndex); };
            DpiChanged += (o, e) => BeginInvoke((Action)FitWorkingArea);
            ResumeLayout(true);
        }

        void FitWorkingArea()
        {
            var area = Screen.FromHandle(Handle).WorkingArea;
            int margin = D(12);
            int maxWidth = Math.Max(240, area.Width - margin * 2);
            int maxHeight = Math.Max(200, area.Height - margin * 2);
            MinimumSize = new Size(Math.Min(D(480), maxWidth), Math.Min(D(320), maxHeight));
            Size = new Size(Math.Min(Width, maxWidth), Math.Min(Height, maxHeight));
            Left = Math.Max(area.Left + margin, Math.Min(Left, area.Right - Width - margin));
            Top = Math.Max(area.Top + margin, Math.Min(Top, area.Bottom - Height - margin));
        }

        void OnClosing(object sender, FormClosingEventArgs e)
        {
            if (!busy) return;
            if (MessageBox.Show(this, "Прервать установку? Уже сделанное будет отменено.", Text,
                    MessageBoxButtons.YesNo, MessageBoxIcon.Warning) == DialogResult.Yes && cts != null)
                cts.Cancel();
            e.Cancel = true;
        }

        void SetHeader(string h, string sub)
        {
            header.Text = h;
            subHeader.Text = sub;
        }

        /// <summary>Абзац текста с переносом строк; top и left — в точках при 96 dpi.</summary>
        Label Para(string text, int top, int left = 0, Color? color = null)
        {
            var l = new Label { Left = body.Padding.Left + D(left), Top = body.Padding.Top + D(top), Width = BodyWidth - D(left) };
            if (color.HasValue) l.ForeColor = color.Value;
            body.Controls.Add(l);
            SetText(l, text);
            return l;
        }

        /// <summary>Текст абзаца и высота по нему (с переносом по ширине).</summary>
        static void SetText(Label l, string text)
        {
            l.Text = text;
            l.Height = TextRenderer.MeasureText(text.Length == 0 ? " " : text, l.Font, new Size(l.Width, int.MaxValue),
                TextFormatFlags.WordBreak).Height + 2;
        }

        /// <summary>Поставить элемент под предыдущим с отступом gap (в точках при 96 dpi).</summary>
        static T Below<T>(T c, Control prev, int gap, float scale) where T : Control
        {
            c.Top = BottomRelativeTo(prev, c.Parent) + (int)Math.Round(gap * scale);
            return c;
        }

        T Below<T>(T c, Control prev, int gap) where T : Control { return Below(c, prev, gap, scale); }

        static int BottomRelativeTo(Control control, Control parent)
        {
            int bottom = control.Bottom;
            Control current = control.Parent;
            while (current != parent && current != null)
            {
                bottom += current.Top;
                current = current.Parent;
            }
            if (current == null)
                throw new InvalidOperationException("Controls must share a parent or be in its child tree.");
            return bottom;
        }

        T PlaceIn<T>(Control parent, T c, int left, int top) where T : Control
        {
            c.Left = D(left);
            c.Top = D(top);
            parent.Controls.Add(c);
            return c;
        }

        T Place<T>(T c, int left, int top, int width = -1, int height = -1) where T : Control
        {
            c.Left = body.Padding.Left + D(left);
            c.Top = body.Padding.Top + D(top);
            if (width >= 0) c.Width = D(width);
            if (height >= 0) c.Height = D(height);
            body.Controls.Add(c);
            return c;
        }

        void Show(int p)
        {
            page = p;
            body.AutoScrollPosition = Point.Empty;
            body.Controls.Clear();
            back.Enabled = p > 0 && p < PageInstallIndex;
            next.Enabled = true;
            next.Text = "Далее >";
            cancel.Enabled = true;
            switch (p)
            {
                case PageWelcomeIndex: PageWelcome(); break;
                case PageAnalysisIndex: PageAnalysis(); break;
                case PageActionIndex: PageAction(); break;
                case PageModeIndex: PageMode(); break;
                case PageFoldersIndex: PageFolders(); break;
                case PageInstallIndex: PageInstall(); break;
                case PageDoneIndex: PageDone(); break;
            }
        }

        void Next()
        {
            switch (page)
            {
                case PageWelcomeIndex: Show(PageAnalysisIndex); break;
                case PageAnalysisIndex: Show(PageActionIndex); break;
                case PageActionIndex:
                    if (s.Report.Existing == null && s.Options.ActionSpecified && s.Options.Action != "install")
                    {
                        ExitCode = ExitCodes.Error;
                        ShowError("Действие «" + s.Options.Action + "» требует существующей установки SmarTrain.");
                        return;
                    }
                    s.Options.Action = rbActionRepair.Checked ? "repair" : rbActionModify.Checked ? "modify"
                        : rbActionUninstall.Checked ? "uninstall" : "install";
                    s.Options.ActionSpecified = true;
                    if (s.Options.Action == "uninstall")
                    {
                        ExitCode = s.RunUninstallInteractive();
                        Close();
                        return;
                    }
                    Show(PageModeIndex);
                    break;
                case PageModeIndex:
                    if (rbExisting.Checked && cbPython.SelectedItem == null) return;
                    if (s.Options.Action == "repair" && s.Report.Existing != null &&
                        string.Equals(s.Report.Existing.ComputeProfile, "cuda", StringComparison.OrdinalIgnoreCase) &&
                        !s.Report.CudaSupported)
                    {
                        MessageBox.Show(this, "Для восстановления текущего CUDA-профиля нужен совместимый NVIDIA GPU и драйвер. Чтобы переключиться на CPU, запустите установщик с /action=modify.",
                            Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                        return;
                    }
                    if (s.Options.Compute == "cuda" && !s.Report.CudaSupported)
                    {
                        MessageBox.Show(this, s.Report.CudaReason, Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                        return;
                    }
                    Show(PageFoldersIndex);
                    break;
                case PageFoldersIndex:
                    if (!BuildPlan()) return;
                    if (s.NeedsElevation(plan)) { Elevate(); return; }
                    Show(PageInstallIndex);
                    break;
                case PageDoneIndex:
                    if (chkLaunch != null && chkLaunch.Checked && s.Installed != null)
                        TryStart(s.Installed.LauncherExe, "learn");
                    Close();
                    break;
            }
        }

        // --- страницы ------------------------------------------------------------

        void PageWelcome()
        {
            string actionTitle = s.Options.Action == "repair" ? "Восстановление установки SmarTrain"
                : s.Options.Action == "modify" ? "Изменение установки SmarTrain"
                : "Установка SmarTrain";
            SetHeader(actionTitle + " " + BuildVersion.Text, "Среда для обучения и разработки систем технического зрения");
            var about = Para("SmarTrain объединяет инструменты командной строки для подготовки данных, обучения, проверки "
               + "и анализа моделей компьютерного зрения с локальным интерактивным курсом.\n\n"
               + "Курс открывается в браузере и включает теорию, практические задания и проверку решений. В комплект входят "
               + "закреплённая учебная модель YOLO, документация и изолированное окружение Python.\n\n"
               + "Папки Workspace и Learn хранятся отдельно от программы и остаются при обновлении или удалении.", 0);
            var net = Para(s.IsLite
                    ? "Lite получит общий комплект и выбранный профиль CPU/CUDA из локального источника, кэша или интернета. Размер выбранного профиля показан на следующем шаге."
                    : "Full включает профили CPU и CUDA; при установке будет использоваться только выбранный профиль. Интернет для установки не нужен.", 0, 0, Color.DimGray);
            net.Top = about.Bottom + D(18);
            Para("Нажмите «Далее», чтобы продолжить.", 0, 0, Color.DimGray).Top = net.Bottom + D(6);
        }

        void PageAnalysis()
        {
            SetHeader("Проверка компьютера", "Установщик смотрит, что уже есть на компьютере");
            var summary = Para("Проверяю…", 0);
            var details = new TextBox
            {
                Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Both, WordWrap = false,
                BackColor = Color.White, Font = new Font("Consolas", 8.5f), Visible = false,
            };
            Place(details, 0, 0);
            details.Width = BodyWidth;
            details.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            var more = Place(new Button { Text = "Подробности", Visible = false, AutoSize = true }, 0, 0);
            more.Click += (o, e) =>
            {
                details.Visible = !details.Visible;
                more.Text = details.Visible ? "Скрыть подробности" : "Подробности";
            };
            Action fill = () =>
            {
                SetText(summary, Summary(s.Report));
                Below(more, summary, 10);
                Below(details, more, 8);
                details.Height = body.ClientSize.Height - body.Padding.Bottom - details.Top;
                details.Text = s.Report.Describe(s.IsLite).Replace("\n", "\r\n");
                more.Visible = true;
            };
            if (s.Report != null) { fill(); return; }
            next.Enabled = back.Enabled = false;
            busy = true;
            Task.Run(() => s.Analyze()).ContinueWith(t =>
            {
                busy = false;
                back.Enabled = true;
                if (t.Exception != null)
                {
                    SetText(summary, "Не удалось проверить компьютер: " + t.Exception.InnerException.Message);
                    return;
                }
                fill();
                next.Enabled = true;
            }, TaskScheduler.FromCurrentSynchronizationContext());
        }

        void PageAction()
        {
            bool found = s.Report != null && s.Report.Existing != null;
            SetHeader("Действие", found
                ? "Выберите, что сделать с установленной SmarTrain"
                : "Установка ещё не найдена на этом компьютере");
            int top = 0;
            rbActionInstall = AddActionOption(found ? "Обновить SmarTrain" : "Установить SmarTrain",
                found ? "Подготовить и проверить новую версию, затем переключить запуск на неё."
                    : "Установить программу, CLI, выбранный профиль Python, Learn и документацию.",
                top, true, s.Options.Action == "install", out top);
            rbActionRepair = AddActionOption("Восстановить текущую установку",
                "Переустановить выбранный профиль и сохранить текущие параметры и пользовательские папки.",
                top, found, s.Options.Action == "repair", out top);
            rbActionModify = AddActionOption("Изменить параметры установки",
                "Выбрать другой профиль CPU/CUDA или режим Python; Workspace и Learn сохранятся.",
                top, found, s.Options.Action == "modify", out top);
            rbActionUninstall = AddActionOption("Удалить SmarTrain",
                "Удалить программу и её ярлыки. Workspace, Learn, прогресс и результаты останутся.",
                top, found, s.Options.Action == "uninstall", out top);
            if (!found && !(s.Options.ActionSpecified && s.Options.Action != "install"))
                Para("Существующей установки нет, поэтому доступны только установка и настройка нового профиля.", top + D(2), 0, Color.DimGray);
            next.Text = "Продолжить";
        }

        RadioButton AddActionOption(string title, string detail, int top, bool enabled, bool selected, out int nextTop)
        {
            var radio = Place(new RadioButton { Text = title, AutoSize = true, Enabled = enabled, Checked = selected }, 0, top);
            var note = Place(new Label { ForeColor = Color.DimGray }, 20, radio.Bottom + D(2));
            note.Width = BodyWidth - D(20);
            SetText(note, detail);
            nextTop = note.Bottom + D(8);
            return radio;
        }

        /// <summary>Короткий понятный итог проверки (подробности — под кнопкой).</summary>
        string Summary(SystemReport r)
        {
            var lines = new List<string>();
            if (r.Existing != null)
                lines.Add("• Уже установлен SmarTrain " + r.Existing.Version + " — он будет обновлён, ваши программы сохранятся.");
            var good = r.SuitablePythons.ToList();
            if (good.Count == 0)
                lines.Add("• Будет установлен собственный Python " + s.Payload.PythonVersion + " — ничего дополнительно ставить не нужно.");
            else
                lines.Add("• Найден подходящий Python " + good[0].Version + ". Рекомендуем всё же собственный Python — "
                        + "он не зависит от того, что установлено в системе.");
            lines.Add(s.IsLite
                ? "• Lite возьмёт только общий комплект и выбранный профиль CPU/CUDA из сети, кэша или локальной Full-папки."
                : "• Full включает профили CPU и CUDA; будет установлен только выбранный профиль.");
            lines.Add("");
            lines.Add("Всё готово к установке.");
            return string.Join("\n", lines);
        }

        void PageMode()
        {
            SetHeader("Среда и вычисления", "Выберите Python и профиль CPU/CUDA для этой установки");
            var pythonChoices = Place(new Panel
            {
                Name = "pythonModeChoices", BackColor = Color.Transparent, TabStop = false,
            }, 0, 0);
            pythonChoices.Width = BodyWidth;
            rbOwn = PlaceIn(pythonChoices, new RadioButton
            {
                Text = "Собственный Python " + s.Payload.PythonVersion + " (рекомендуется)",
                Font = new Font(BaseFont, FontStyle.Bold), Checked = true, AutoSize = true,
            }, 0, 0);
            var ownText = Below(Para("Переносимый CPython 3.13 в каталоге программы. Он не меняет системные пакеты.", 0, 20), rbOwn, 2);
            rbExisting = PlaceIn(pythonChoices,
                new RadioButton { Text = "Уже установленный Python", Font = new Font(BaseFont, FontStyle.Bold), AutoSize = true },
                0, ownText.Bottom + D(16) - pythonChoices.Top);
            pythonChoices.Height = rbExisting.Bottom + D(2);
            var existingText = Below(Para("Подойдёт только CPython 3.13 x64. Пакеты ставятся в отдельное окружение.", 0, 20), rbExisting, 2);
            cbPython = Below(Place(new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList }, 20, 0), existingText, 8);
            cbPython.Width = BodyWidth - D(20);
            var info = Below(Para("", 0, 20, Color.DimGray), cbPython, 8);
            var suitable = s.Report.SuitablePythons.ToList();
            foreach (var p in suitable) cbPython.Items.Add(p);
            if (suitable.Count == 0)
            {
                rbExisting.Enabled = cbPython.Enabled = false;
                SetText(info, "Подходящий CPython 3.13 x64 не найден.");
            }
            else
            {
                cbPython.SelectedIndex = 0;
                Action showNotes = () =>
                {
                    var p = cbPython.SelectedItem as PythonInfo;
                    SetText(info, p == null ? "" : string.Join("\n", p.Notes));
                };
                cbPython.SelectedIndexChanged += (o, e) => { showNotes(); rbExisting.Checked = true; };
                showNotes();
            }
            string selectedMode = s.Options.Mode ?? (s.Report.Existing != null ? s.Report.Existing.Mode : "own");
            if (selectedMode == "existing" && suitable.Count > 0)
            {
                rbExisting.Checked = true;
                if (s.Report.Existing != null && !string.IsNullOrWhiteSpace(s.Report.Existing.BasePython))
                {
                    int existingIndex = suitable.FindIndex(p => string.Equals(p.Exe, s.Report.Existing.BasePython, StringComparison.OrdinalIgnoreCase));
                    if (existingIndex >= 0) cbPython.SelectedIndex = existingIndex;
                }
            }

            var computeTitle = Below(Place(new Label { Text = "Профиль вычислений:", Font = new Font(BaseFont, FontStyle.Bold), AutoSize = true }, 0, 0), info, 18);
            var computeChoices = new Panel
            {
                Name = "computeProfileChoices", Left = body.Padding.Left,
                Top = computeTitle.Bottom + D(6), Width = BodyWidth, Height = BodyHeight,
                BackColor = Color.Transparent, TabStop = false,
            };
            body.Controls.Add(computeChoices);
            rbCpu = PlaceIn(computeChoices, new RadioButton { Text = "CPU — работает без NVIDIA GPU", AutoSize = true }, 20, 0);
            rbCuda = Below(PlaceIn(computeChoices,
                new RadioButton { Text = "NVIDIA GPU / CUDA 12.8", AutoSize = true }, 20, 0), rbCpu, 4);
            computeChoices.Height = rbCuda.Bottom + D(2);
            var computeInfo = Below(Para(s.Report.GpuSummary + "\n" + s.Report.CudaReason + "\n"
                + ProfileSizeText("cpu") + "\n" + ProfileSizeText("cuda"), 0, 20, Color.DimGray), rbCuda, 2);
            rbCuda.Enabled = s.Report.CudaSupported;
            string selectedCompute = s.Options.Compute == "auto"
                ? (s.Report.Existing != null ? s.Report.Existing.ComputeProfile : s.Report.RecommendedCompute)
                : s.Options.Compute;
            if (selectedCompute == "cuda" && !s.Report.CudaSupported && s.Options.Action != "repair") selectedCompute = "cpu";
            rbCpu.Checked = selectedCompute != "cuda";
            rbCuda.Checked = selectedCompute == "cuda";
            if (s.Options.Action == "repair")
            {
                rbOwn.Enabled = rbExisting.Enabled = cbPython.Enabled = false;
                rbCpu.Enabled = selectedCompute == "cpu";
                rbCuda.Enabled = selectedCompute == "cuda" && s.Report.CudaSupported;
            }
        }

        string ProfileSizeText(string profile)
        {
            var info = s.Payload.Profile(profile);
            long download = Json.Long(info, "download_bytes");
            long peak = Json.Long(info, "peak_temporary_bytes_estimate");
            return profile.ToUpperInvariant() + ": загрузка/комплект около " + SizeText(download)
                + ", временное место около " + SizeText(peak) + ".";
        }

        static string SizeText(long bytes)
        {
            return (bytes / (double)(1024L * 1024 * 1024)).ToString("0.0") + " ГиБ";
        }

        void PageFolders()
        {
            SetHeader("Папки и ярлыки", "Куда установить программу и где хранить данные пользователей");
            bool allUsers = s.Options.AllUsersSpecified ? s.Options.AllUsers :
                s.Report.Existing != null ? s.Report.Existing.AllUsers : s.Options.AllUsers;
            string defDir = s.Options.Dir ?? (s.Report.Existing != null ? s.Report.ExistingDir : InstallPlan.DefaultProgramDir(allUsers));
            int browseW = 96, gap = 8;
            int boxW = (int)Math.Round((BodyWidth - D(browseW + gap)) / scale);

            var l1 = Para("Папка программы:", 0);
            tbDir = Below(Place(new TextBox { Text = defDir }, 0, 0, boxW), l1, 4);
            var bDir = Place(new Button { Text = "Обзор…", AutoSize = true, MinimumSize = new Size(D(96), D(30)) }, boxW + gap, 0, browseW);
            bDir.Top = tbDir.Top;
            bDir.Click += (o, e) => Browse(tbDir);
            var l2 = Below(Para("Корневая папка данных пользователя (Workspace и Learn сохраняются при удалении):", 0), bDir, 14);
            string defaultUserRoot = !string.IsNullOrWhiteSpace(s.Options.UserDir) ? s.Options.UserDir
                : s.Report.Existing != null && !string.IsNullOrWhiteSpace(s.Report.Existing.UserDir)
                    ? s.Report.Existing.UserDir : InstallRecord.DefaultUserDir();
            tbUser = Below(Place(new TextBox { Text = defaultUserRoot }, 0, 0, boxW), l2, 4);
            var bUser = Place(new Button { Text = "Обзор…", AutoSize = true, MinimumSize = new Size(D(96), D(30)) }, boxW + gap, 0, browseW);
            bUser.Top = tbUser.Top;
            bUser.Click += (o, e) => Browse(tbUser);

            chkAllUsers = Below(Place(new CheckBox { Text = "Для всех пользователей компьютера (нужны права администратора)", AutoSize = true, Checked = allUsers }, 0, 0), bUser, 16);
            bool desktopMain = s.Options.DesktopMainSpecified ? s.Options.DesktopMain : s.Report.Existing != null && s.Report.Existing.DesktopMain;
            bool desktopLearn = s.Options.DesktopLearnSpecified ? s.Options.DesktopLearn : s.Report.Existing != null && s.Report.Existing.DesktopLearn;
            chkDesktopMain = Below(Place(new CheckBox { Text = "Ярлык SmarTrain на рабочем столе", AutoSize = true, Checked = desktopMain }, 0, 0), chkAllUsers, 6);
            chkDesktopLearn = Below(Place(new CheckBox { Text = "Ярлык SmarTrain — Обучение на рабочем столе", AutoSize = true, Checked = desktopLearn }, 0, 0), chkDesktopMain, 4);
            const string everyUser = "«Документы\\SmarTrain» каждого пользователя";
            chkAllUsers.CheckedChanged += (o, e) =>
            {
                tbDir.Text = InstallPlan.DefaultProgramDir(chkAllUsers.Checked);
                tbUser.Enabled = bUser.Enabled = !chkAllUsers.Checked;
                tbUser.Text = chkAllUsers.Checked ? everyUser : InstallRecord.DefaultUserDir();
            };
            if (allUsers) { tbUser.Enabled = bUser.Enabled = false; tbUser.Text = everyUser; }
            var keepProgress = Below(Place(new RadioButton { Text = "Сохранить прогресс курса",
                AutoSize = true, Checked = !s.Options.ResetProgress }, 0, 0), chkDesktopLearn, 14);
            resetProgress = Below(Place(new RadioButton { Text = "Сбросить прогресс курса после установки",
                AutoSize = true, Checked = s.Options.ResetProgress }, 0, 0), keepProgress, 4);
            var menuText = Below(Para("В меню «Пуск» появятся ярлыки консоли, обучения, документации и удаления. Ярлыки рабочего стола выбираются отдельно.", 0, 0, Color.DimGray), resetProgress, 12);
            if (s.Report.Existing != null)
                Below(Para("Найдена версия " + s.Report.Existing.Version + ". Она будет заменена, только если оставить ту же папку программы; ваши работы останутся.",
                     0, 0, Color.DarkGreen), menuText, 8);
            next.Text = s.Options.Action == "repair" ? "Восстановить"
                : s.Options.Action == "modify" ? "Изменить" : "Установить";
        }

        void Browse(TextBox tb)
        {
            using (var d = new FolderBrowserDialog { SelectedPath = Directory.Exists(tb.Text) ? tb.Text : "" })
                if (d.ShowDialog(this) == DialogResult.OK) tb.Text = d.SelectedPath;
        }

        bool BuildPlan()
        {
            string dir = tbDir.Text.Trim();
            if (dir.Length == 0 || !Path.IsPathRooted(dir))
            {
                MessageBox.Show(this, "Укажите полный путь к папке программы.", Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return false;
            }
            bool sameAsExisting = s.Report.Existing != null && Engine.SameDirectory(dir, s.Report.ExistingDir);
            if (!sameAsExisting && Directory.Exists(dir) && Directory.EnumerateFileSystemEntries(dir).Any())
            {
                MessageBox.Show(this, "Папка " + dir + " не пуста. Выберите пустую или новую папку.", Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return false;
            }
            plan = new InstallPlan
            {
                OwnPython = rbOwn.Checked,
                Existing = rbExisting.Checked ? cbPython.SelectedItem as PythonInfo : null,
                ProgramDir = dir,
                AllUsers = chkAllUsers.Checked,
                UserDir = chkAllUsers.Checked ? null : NullIfDefault(tbUser.Text.Trim()),
                WorkspaceDir = NullIfDefaultPath(s.Options.WorkspaceDir ?? (s.Report.Existing == null ? null : s.Report.Existing.WorkspacePath)),
                LearnDir = NullIfDefaultPath(s.Options.LearnDir ?? (s.Report.Existing == null ? null : s.Report.Existing.LearnPath)),
                ComputeProfile = rbCuda.Checked ? "cuda" : "cpu",
                DesktopMain = chkDesktopMain.Checked,
                DesktopLearn = chkDesktopLearn.Checked,
                ResetProgress = resetProgress.Checked,
                ArpKeyName = s.Options.ArpKeyName,
                VsCode = s.Options.VsCode ? s.Report.VsCode : null,
                StartMenuOverride = s.Options.StartMenu,
                RegisterArp = !s.Options.NoArp,
                Quiet = s.Options.Quiet,
            };
            string actionError = s.ValidateAction(plan);
            if (actionError != null)
            {
                MessageBox.Show(this, actionError, Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return false;
            }
            if (plan.ResetProgress)
            {
                string root = plan.LearnDir ?? Path.Combine(plan.UserDir ?? InstallRecord.DefaultUserDir(), "Learn");
                if (MessageBox.Show(this, "После установки сбросить зачёты, ответы и подсказки во всех профилях курса в папке\n"
                    + root + "?\n\nПроекты, попытки и результаты сохранятся. Прежний прогресс останется в резервной копии.",
                    Text, MessageBoxButtons.YesNo, MessageBoxIcon.Warning, MessageBoxDefaultButton.Button2) != DialogResult.Yes)
                    return false;
                // Keep the confirmed path even when elevation changes the account.
                plan.ResetRoot = root;
                s.Options.ResetRoot = root;
            }
            // те же решения — в параметры (для повторного запуска с правами или полного установщика)
            s.Options.Mode = plan.OwnPython ? "own" : "existing";
            s.Options.Python = plan.Existing != null ? plan.Existing.Exe : null;
            s.Options.Dir = plan.ProgramDir;
            s.Options.UserDir = plan.UserDir;
            s.Options.AllUsers = plan.AllUsers;
            s.Options.AllUsersSpecified = true;
            s.Options.DesktopMain = plan.DesktopMain;
            s.Options.DesktopLearn = plan.DesktopLearn;
            s.Options.ResetProgress = plan.ResetProgress;
            s.Options.Compute = plan.ComputeProfile;
            return true;
        }

        static string NullIfDefault(string dir)
        {
            return string.Equals(dir, InstallRecord.DefaultUserDir(), StringComparison.OrdinalIgnoreCase) ? null : dir;
        }

        static string NullIfDefaultPath(string path)
        {
            return string.IsNullOrWhiteSpace(path) ? null : Path.GetFullPath(path);
        }

        void Elevate()
        {
            try
            {
                Process.Start(new ProcessStartInfo(Assembly.GetExecutingAssembly().Location, s.Options.ToArgs(false, true))
                { UseShellExecute = true, Verb = "runas" });
                ExitCode = ExitCodes.Ok;
                Close();
            }
            catch (System.ComponentModel.Win32Exception)
            {
                MessageBox.Show(this, "Без прав администратора можно поставить SmarTrain только для себя.",
                                Text, MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
        }

        void BuildInstallView()
        {
            SetHeader("Установка", "Загружаю и проверяю выбранный runtime до переключения SmarTrain");
            back.Enabled = next.Enabled = false;
            stage = Place(new Label { Text = "Подготовка…", AutoEllipsis = true }, 0, 0, -1, 22);
            stage.Width = BodyWidth;
            bar = Place(new ProgressBar(), 0, 26, -1, 20);
            bar.Width = BodyWidth;
            logBox = Place(new TextBox
            {
                Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical,
                BackColor = Color.White, Font = new Font("Consolas", 8.5f),
            }, 0, 56);
            logBox.Width = BodyWidth;
            logBox.Height = Math.Max(D(80), BodyHeight - D(56));
            logBox.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            bar.Anchor = stage.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
        }

        void PageInstall()
        {
            BuildInstallView();
            Action<string> onLine = text => { if (IsHandleCreated) BeginInvoke((Action)(() => logBox.AppendText(text + "\r\n"))); };
            s.Log.Line += onLine;
            busy = true;
            cts = new CancellationTokenSource();
            var token = cts.Token;
            Task.Run(() =>
            {
                if (s.Report == null) s.Analyze();
                if (plan == null)
                {
                    string err;
                    plan = s.PlanFromOptions(out err);
                    if (plan == null) throw new InvalidOperationException(err);
                }
                string actionError = s.ValidateAction(plan);
                if (actionError != null) throw new InvalidOperationException(actionError);
                return s.Install(plan, (pct, text) => BeginInvoke((Action)(() => { bar.Value = Math.Min(100, pct); stage.Text = text; })), token);
            }, token).ContinueWith(t =>
            {
                busy = false;
                s.Log.Line -= onLine;
                if (t.IsCanceled || (t.Exception != null && t.Exception.InnerException is OperationCanceledException))
                {
                    ExitCode = ExitCodes.Cancelled;
                    Close();
                    return;
                }
                if (t.Exception != null)
                {
                    var e = t.Exception.InnerException;
                    if (e is DownloadFailedException) { OfferFull("Не удалось скачать нужные файлы:\n" + e.Message); return; }
                    if (e is LongPathException) { ShowLongPathFailure(e.Message); return; }
                    if (e is RuntimeValidationException && ((RuntimeValidationException)e).Profile == "cuda")
                    { ShowCudaFailure(e.Message); return; }
                    ExitCode = e is InsufficientSpaceException ? ExitCodes.DiskFull : ExitCodes.Error;
                    ShowError(e.Message);
                    return;
                }
                ExitCode = ExitCodes.Ok;
                Show(PageDoneIndex);
            }, TaskScheduler.FromCurrentSynchronizationContext());
        }

        void ShowError(string message)
        {
            SetHeader("Установка не удалась", "Действующая установка и пользовательские данные сохранены");
            body.AutoScrollPosition = Point.Empty;
            body.Controls.Clear();
            string logCopy = Path.Combine(Path.GetTempPath(), "SmarTrainSetup.log");
            s.Log.CopyTo(logCopy);
            Para(message + "\n\nПодробности в журнале:\n" + logCopy, 0);
            next.Text = "Закрыть";
            next.Enabled = true;
            back.Enabled = false;
            page = PageDoneIndex;
            chkLaunch = null;
        }

        void ShowCudaFailure(string detail)
        {
            SetHeader("CUDA не прошла проверку", "Действующая SmarTrain-установка и рабочие данные не переключались");
            body.AutoScrollPosition = Point.Empty;
            body.Controls.Clear();
            Para(detail + "\n\nМожно повторить проверку CUDA, попробовать CPU или отменить установку.", 0);
            var retry = Place(new Button { Text = "Повторить CUDA" }, 0, 0, 142, 32);
            var cpu = Place(new Button { Text = "Продолжить с CPU" }, 150, 0, 150, 32);
            var close = Place(new Button { Text = "Отмена" }, 308, 0, 100, 32);
            int top = body.Controls.OfType<Label>().Last().Bottom + D(16);
            retry.Top = cpu.Top = close.Top = top;
            retry.Click += (sender, args) =>
            {
                s.Options.Compute = "cuda";
                plan = null;
                Show(PageInstallIndex);
            };
            cpu.Click += (sender, args) =>
            {
                s.Options.Compute = "cpu";
                if (plan != null) plan.ComputeProfile = "cpu";
                Show(PageInstallIndex);
            };
            close.Click += (sender, args) => { ExitCode = ExitCodes.CudaFailed; Close(); };
            page = PageDoneIndex;
            next.Enabled = back.Enabled = false;
            cancel.Enabled = false;
        }

        void ShowLongPathFailure(string detail)
        {
            SetHeader("Слишком длинный путь", "Windows не сможет безопасно установить все файлы SmarTrain в выбранный каталог");
            body.AutoScrollPosition = Point.Empty;
            body.Controls.Clear();
            Para(detail + "\n\nМожно указать более короткий каталог или отдельно включить поддержку длинных путей Windows. Включение изменит системную настройку и потребует подтверждения UAC.", 0);
            int top = body.Controls.OfType<Label>().Last().Bottom + D(16);
            var shorter = Place(new Button { Text = "Выбрать короткий путь" }, 0, top, 180, 34);
            var enable = Place(new Button { Text = "Включить поддержку (UAC)" }, 190, top, 210, 34);
            var close = Place(new Button { Text = "Закрыть" }, 410, top, 100, 34);
            shorter.Click += (sender, args) => Show(PageFoldersIndex);
            enable.Click += (sender, args) =>
            {
                try
                {
                    LongPathPolicy.EnableWithElevation();
                    var restart = new ProcessStartInfo(Assembly.GetExecutingAssembly().Location, s.Options.ToArgs(false, false))
                    { UseShellExecute = true, WorkingDirectory = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location) };
                    Process.Start(restart);
                    ExitCode = ExitCodes.Ok;
                    Close();
                }
                catch (Exception e)
                {
                    MessageBox.Show(this, "Поддержка длинных путей не включена.\n\n" + e.Message, Text,
                        MessageBoxButtons.OK, MessageBoxIcon.Warning);
                }
            };
            close.Click += (sender, args) => { ExitCode = ExitCodes.Error; Close(); };
            page = PageDoneIndex;
            next.Enabled = back.Enabled = false;
            cancel.Enabled = false;
        }

        void PageDone()
        {
            SetHeader("SmarTrain установлен", "Всё готово");
            string user = s.Installed != null ? s.Installed.ResolveUserDir() : "";
            var done = Para("SmarTrain " + BuildVersion.Text + " установлен.\n\n"
               + "• В меню «Пуск» доступны консоль, обучение и локальная документация.\n"
               + "• Пользовательские каталоги Workspace и Learn: " + user + "\n"
               + "• Выбранный профиль: " + (s.Installed == null ? s.Options.Compute : s.Installed.ComputeProfile).ToUpperInvariant() + ".\n"
               + "• Удаление сохраняет Workspace и Learn."
               + (plan == null || plan.ResetMessage == null ? "" : "\n• " + plan.ResetMessage), 0);
            chkLaunch = Below(Place(new CheckBox { Text = "Открыть учебный помощник", AutoSize = true, Checked = true }, 0, 0), done, 16);
            next.Text = "Готово";
            back.Enabled = false;
            cancel.Enabled = false;
        }

        static void TryStart(string exe, string args)
        {
            try { Process.Start(new ProcessStartInfo(exe, args) { UseShellExecute = false }); } catch (Exception) { }
        }

        // --- переход на полный установщик ---------------------------------------------

        void OfferFull(string reason)
        {
            using (var d = new FallbackDialog(s, reason))
            {
                var r = d.ShowDialog(this);
                if (r == DialogResult.OK && d.SourceDirectory != null)
                {
                    s.Options.Source = d.SourceDirectory;
                    plan = null;
                    Show(PageInstallIndex);
                }
                else if (page == PageInstallIndex)
                {
                    ExitCode = ExitCodes.DownloadFailed;
                    ShowError(reason);
                }
            }
        }
    }
}
