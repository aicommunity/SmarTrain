using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows.Forms;

namespace SmarTrain.Setup
{
    internal static class Program
    {
        public const string Title = "Установка SmarTrain";

        [STAThread]
        static int Main(string[] args)
        {
            int? configuredExit = DpiBootstrap.Run(args);
            if (configuredExit.HasValue) return configuredExit.Value;
            AppContext.SetSwitch("Switch.System.IO.BlockLongPaths", false);
            if (args.Length == 1 && string.Equals(args[0], "/internal-gpu-probe", StringComparison.OrdinalIgnoreCase))
                return GpuProbe.RunProbeProcess();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            var opt = Options.Parse(args);
            if (opt.Errors.Count > 0)
            {
                string msg = opt.Errors.Contains("help") ? Options.Help : string.Join("\n", opt.Errors) + "\n\n" + Options.Help;
                if (!opt.Quiet) MessageBox.Show(msg, Title);
                Console.Error.WriteLine(msg);
                return opt.Errors.Contains("help") ? 0 : ExitCodes.BadArgs;
            }
            var session = new Session(opt);
            try
            {
                if (opt.Action == "uninstall")
                    return opt.Quiet ? session.RunUninstallQuiet() : session.RunUninstallInteractive();
                if (opt.Quiet) return session.RunQuiet();
                using (var form = new WizardForm(session))
                {
                    Application.Run(form);
                    return form.ExitCode;
                }
            }
            catch (Exception e)
            {
                session.Log.Write("Ошибка: " + e);
                if (!opt.Quiet) MessageBox.Show(e.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return ExitCodes.Error;
            }
            finally
            {
                session.Dispose();
            }
        }
    }

    /// <summary>Общее для мастера и тихого режима: комплект, журнал, анализ, установка, переход на полный.</summary>
    internal sealed class Session : IDisposable
    {
        public readonly Options Options;
        public readonly Log Log;
        public readonly Payload Payload;
        public readonly string TempDir;
        public readonly string ProbePath;
        public SystemReport Report;
        public InstallRecord Installed;

        public Session(Options options)
        {
            Options = options;
            TempDir = Path.Combine(Path.GetTempPath(), "smartrain-setup-" + Process.GetCurrentProcess().Id);
            Directory.CreateDirectory(TempDir);
            Log = new Log(options.LogFile ?? Path.Combine(TempDir, "install.log"));
            Payload = new Payload();
            ProbePath = Path.Combine(TempDir, "probe.py");
            Payload.ExtractResource("probe.py", ProbePath);
            Log.Write("SmarTrain " + BuildVersion.Text + (Payload.IsFull ? " (полный установщик)" : " (lite-установщик)"));
        }

        public bool IsLite { get { return !Payload.IsFull; } }

        public SystemReport Analyze()
        {
            Report = Analysis.Run(Payload, ProbePath, Options.Dir, Options.ArpKeyName, Log.Write);
            Log.Write(Report.Describe(IsLite));
            return Report;
        }

        /// <summary>План из параметров командной строки (тихий режим, повторный запуск).</summary>
        public InstallPlan PlanFromOptions(out string error)
        {
            error = null;
            bool sameExisting = Report.Existing != null && (string.IsNullOrWhiteSpace(Options.Dir) ||
                Engine.SameDirectory(Options.Dir, Report.ExistingDir));
            bool allUsers = Options.AllUsersSpecified ? Options.AllUsers :
                sameExisting ? Report.Existing.AllUsers : Options.AllUsers;
            string requestedMode = Options.Mode ?? (sameExisting ? Report.Existing.Mode : "own");
            var plan = new InstallPlan
            {
                AllUsers = allUsers,
                ProgramDir = Options.Dir ?? (Report.Existing != null ? Report.ExistingDir : InstallPlan.DefaultProgramDir(Options.AllUsers)),
                UserDir = Options.UserDir ?? (sameExisting ? Report.Existing.UserDir : null),
                WorkspaceDir = Options.WorkspaceDir ?? (sameExisting ? Report.Existing.WorkspacePath : null),
                LearnDir = Options.LearnDir ?? (sameExisting ? Report.Existing.LearnPath : null),
                DesktopMain = Options.DesktopMainSpecified ? Options.DesktopMain : sameExisting && Report.Existing.DesktopMain,
                ResetProgress = Options.ResetProgress,
                ResetRoot = Options.ResetRoot,
                DesktopLearn = Options.DesktopLearnSpecified ? Options.DesktopLearn : sameExisting && Report.Existing.DesktopLearn,
                ComputeProfile = Options.Compute == "auto" ? (sameExisting ? Report.Existing.ComputeProfile : Report.RecommendedCompute) : Options.Compute,
                ArpKeyName = Options.ArpKeyName,
                VsCode = Options.VsCode ? Report.VsCode : null,
                StartMenuOverride = Options.StartMenu,
                RegisterArp = !Options.NoArp,
                Quiet = Options.Quiet,
            };
            if (plan.ComputeProfile == "cuda" && !Report.CudaSupported)
            { error = Report.CudaReason; return null; }
            if (requestedMode == "existing")
            {
                plan.OwnPython = false;
                plan.Existing = string.IsNullOrEmpty(Options.Python)
                    ? (sameExisting && !string.IsNullOrWhiteSpace(Report.Existing.BasePython)
                        ? Report.SuitablePythons.FirstOrDefault(p => string.Equals(p.Exe, Path.GetFullPath(Report.Existing.BasePython), StringComparison.OrdinalIgnoreCase))
                        : Report.SuitablePythons.FirstOrDefault())
                    : Report.Pythons.FirstOrDefault(p => string.Equals(p.Exe, Path.GetFullPath(Options.Python), StringComparison.OrdinalIgnoreCase));
                if (plan.Existing == null) { error = "Подходящий Python не найден"; return null; }
                if (!plan.Existing.Suitable) { error = "Python не подходит: " + string.Join("; ", plan.Existing.Problems); return null; }
            }
            error = ValidateAction(plan);
            if (error != null) return null;
            return plan;
        }

        public string ValidateAction(InstallPlan plan)
        {
            if (Options.Action == "install" || Options.Action == "uninstall") return null;
            if (Options.Action != "repair" && Options.Action != "modify")
                return "Неизвестное действие установщика: " + Options.Action;
            if (Report == null || Report.Existing == null)
                return "Действие «" + Options.Action + "» требует существующую установку SmarTrain.";
            if (!Engine.SameDirectory(plan.ProgramDir, Report.ExistingDir))
                return "Действие «" + Options.Action + "» разрешено только для найденной установки: " + Report.ExistingDir;
            if (Options.Action == "repair")
            {
                InstallRecord existing = Report.Existing;
                if (!string.Equals(plan.ComputeProfile, existing.ComputeProfile, StringComparison.OrdinalIgnoreCase))
                    return "Профиль CPU/CUDA нельзя менять при восстановлении. Выберите действие «modify».";
                bool existingOwnPython = string.Equals(existing.Mode, "own", StringComparison.OrdinalIgnoreCase);
                if (plan.OwnPython != existingOwnPython)
                    return "Режим Python нельзя менять при восстановлении. Выберите действие «modify».";
                if (plan.AllUsers != existing.AllUsers)
                    return "Область установки нельзя менять при восстановлении. Выберите действие «modify».";
                string plannedUserDir = string.IsNullOrWhiteSpace(plan.UserDir)
                    ? InstallRecord.DefaultUserDir() : plan.UserDir;
                if (!Engine.SameDirectory(plannedUserDir, existing.ResolveUserDir()))
                    return "Папку пользовательских данных нельзя менять при восстановлении. Выберите действие «modify».";
                string plannedWorkspace = string.IsNullOrWhiteSpace(plan.WorkspaceDir)
                    ? Path.Combine(plannedUserDir, "Workspace") : plan.WorkspaceDir;
                string plannedLearn = string.IsNullOrWhiteSpace(plan.LearnDir)
                    ? Path.Combine(plannedUserDir, "Learn") : plan.LearnDir;
                if (!Engine.SameDirectory(plannedWorkspace, existing.WorkspaceDir) ||
                    !Engine.SameDirectory(plannedLearn, existing.LearnDir))
                    return "Папки Workspace и Learn нельзя менять при восстановлении. Выберите действие «modify».";
                if (plan.Existing != null && !string.IsNullOrWhiteSpace(existing.BasePython) &&
                    !string.Equals(Path.GetFullPath(plan.Existing.Exe), Path.GetFullPath(existing.BasePython), StringComparison.OrdinalIgnoreCase))
                    return "Python нельзя менять при восстановлении. Выберите действие «modify».";
            }
            return null;
        }

        public bool NeedsElevation(InstallPlan plan)
        {
            bool replacingAllUsers = ExistingForPlan(plan) != null && Report.Existing.AllUsers;
            return !Report.IsAdmin && (plan.AllUsers || replacingAllUsers);
        }

        InstallRecord ExistingForPlan(InstallPlan plan)
        {
            return Report.Existing != null && Engine.SameDirectory(plan.ProgramDir, Report.ExistingDir)
                ? Report.Existing : null;
        }

        public InstallRecord Install(InstallPlan plan, Action<int, string> progress, CancellationToken cancel)
        {
            LongPathPolicy.EnsureSupportedForInstall(plan.ProgramDir,
                Payload.MaxWheelMemberPathChars(plan.ComputeProfile), Report == null ? null : Report.LongPaths);
            var source = new ArtifactSource(Payload, Options.Mirror, Options.Source, Log.Write);
            bool needsRedist = !Engine.HasVCRedist(Log.Write);
            var selected = Payload.ArtifactsFor(plan.ComputeProfile)
                .Where(artifact => plan.OwnPython || artifact.Kind != "python")
                .Where(artifact => needsRedist || artifact.Kind != "prerequisite").ToList();
            EnsureDiskSpace(plan, selected);
            Log.Write("Проверяю " + selected.Count + " файлов выбранного профиля " + plan.ComputeProfile + " до изменения установки.");
            source.Preflight(selected, MapProgress(progress, 0, 20, "Получение комплекта"), cancel);
            var engine = new Engine(Payload, source, Log);
            if (progress != null) engine.Progress += progress;
            Installed = engine.Run(plan, ExistingForPlan(plan), cancel);
            Log.CopyTo(Path.Combine(plan.ProgramDir, "install.log"));
            return Installed;
        }

        void EnsureDiskSpace(InstallPlan plan, IList<Artifact> selected)
        {
            long downloadBytes = selected.Sum(item => item.Size);
            long installedBytes = Json.Long(Payload.Profile(plan.ComputeProfile), "installed_bytes_estimate");
            long largest = selected.Count == 0 ? 0 : selected.Max(item => item.Size);
            string cache = Downloader.CacheDir;
            string program = plan.ProgramDir;
            long cacheFree = AvailableBytes(cache);
            long programFree = AvailableBytes(program);
            bool sameDrive = string.Equals(Path.GetPathRoot(Path.GetFullPath(cache)), Path.GetPathRoot(Path.GetFullPath(program)),
                StringComparison.OrdinalIgnoreCase);
            const long margin = 512L * 1024 * 1024;
            long requiredCache = downloadBytes + largest;
            long requiredProgram = downloadBytes + installedBytes + margin;
            if (sameDrive)
            {
                long required = 2 * downloadBytes + installedBytes + margin;
                if (Math.Max(cacheFree, programFree) < required)
                    throw new InsufficientSpaceException("Недостаточно места на " + Path.GetPathRoot(program) + ". Нужно около "
                        + FormatBytes(required) + ", свободно " + FormatBytes(programFree) + ". Выберите другой диск для программы/кэша или освободите место.");
                return;
            }
            if (cacheFree < requiredCache)
                throw new InsufficientSpaceException("Недостаточно места для кэша установки на " + Path.GetPathRoot(cache)
                    + ". Нужно около " + FormatBytes(requiredCache) + ", свободно " + FormatBytes(cacheFree) + ".");
            if (programFree < requiredProgram)
                throw new InsufficientSpaceException("Недостаточно места для нового runtime на " + Path.GetPathRoot(program)
                    + ". Нужно около " + FormatBytes(requiredProgram) + ", свободно " + FormatBytes(programFree) + ".");
        }

        static long AvailableBytes(string path)
        {
            try { return new DriveInfo(Path.GetPathRoot(Path.GetFullPath(path))).AvailableFreeSpace; }
            catch (Exception e) { throw new InsufficientSpaceException("Не удалось проверить свободное место для " + path + ": " + e.Message); }
        }

        static string FormatBytes(long bytes)
        {
            return (bytes / (double)(1024L * 1024 * 1024)).ToString("0.0") + " ГиБ";
        }

        static Action<long, long> MapProgress(Action<int, string> progress, int from, int to, string title)
        {
            if (progress == null) return null;
            int last = -1;
            return (done, total) =>
            {
                if (total <= 0) return;
                int percent = from + (int)((to - from) * Math.Min(total, done) / total);
                if (percent == last) return;
                last = percent;
                progress(percent, title + ": " + (done >> 20) + " / " + (total >> 20) + " МиБ");
            };
        }

        // --- тихий режим ---------------------------------------------------------

        public int RunQuiet()
        {
            Analyze();
            string error;
            var plan = PlanFromOptions(out error);
            if (plan == null)
            {
                Log.Write(error);
                if (Options.Compute == "cuda" || (Options.Compute == "auto" && Report.Existing != null &&
                    string.Equals(Report.Existing.ComputeProfile, "cuda", StringComparison.OrdinalIgnoreCase) && !Report.CudaSupported))
                    return ExitCodes.CudaFailed;
                if (Options.Action == "repair" || Options.Action == "modify") return ExitCodes.Error;
                return error != null && error.IndexOf("Python", StringComparison.OrdinalIgnoreCase) >= 0
                    ? ExitCodes.NoPython : ExitCodes.Error;
            }
            if (NeedsElevation(plan)) { Log.Write("Для установки для всех пользователей нужны права администратора"); return ExitCodes.NeedAdmin; }
            try
            {
                Install(plan, null, CancellationToken.None);
                Log.Write("Установлено в " + plan.ProgramDir);
                return ExitCodes.Ok;
            }
            catch (DownloadFailedException e)
            {
                Log.Write("Не удалось скачать: " + e.Message);
                return ExitCodes.DownloadFailed;
            }
            catch (RuntimeValidationException e)
            {
                Log.Write(e.Message);
                return e.Profile == "cuda" ? ExitCodes.CudaFailed : ExitCodes.Error;
            }
            catch (InsufficientSpaceException e) { Log.Write(e.Message); return ExitCodes.DiskFull; }
            catch (Exception e)
            {
                Log.Write("Ошибка: " + e.Message);
                return ExitCodes.Error;
            }
        }

        public int RunUninstallQuiet()
        {
            Analyze();
            if (Report.Existing == null) { Log.Write("Установка SmarTrain не найдена."); return ExitCodes.Ok; }
            if (Report.Existing.AllUsers && !Report.IsAdmin)
            { Log.Write("Для удаления установки для всех пользователей запустите установщик с правами администратора."); return ExitCodes.NeedAdmin; }
            if (LearnTrayControl.IsRunning(Report.Existing.LauncherExe))
            { Log.Write("Учебный помощник запущен. Закройте его и повторите удаление."); return ExitCodes.Busy; }
            string preservedLog = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "SmarTrain", "logs", "uninstall.log");
            Log.CopyTo(preservedLog);
            if (!Uninstaller.Remove(Report.Existing, Log.Write)) return ExitCodes.Busy;
            return ExitCodes.Ok;
        }

        public int RunUninstallInteractive()
        {
            Analyze();
            if (Report.Existing == null)
            { MessageBox.Show("Установка SmarTrain не найдена.", Program.Title, MessageBoxButtons.OK, MessageBoxIcon.Information); return ExitCodes.Ok; }
            if (Report.Existing.AllUsers && !Report.IsAdmin)
            { MessageBox.Show("Для удаления SmarTrain для всех пользователей запустите установщик с правами администратора.", Program.Title); return ExitCodes.NeedAdmin; }
            if (LearnTrayControl.IsRunning(Report.Existing.LauncherExe))
            { MessageBox.Show("Сначала завершите учебный помощник через его значок в трее.", Program.Title); return ExitCodes.Busy; }
            if (MessageBox.Show("Удалить SmarTrain? Папки Workspace и Learn с вашими данными останутся на месте.",
                Program.Title, MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return ExitCodes.Cancelled;
            string preservedLog = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "SmarTrain", "logs", "uninstall.log");
            Log.CopyTo(preservedLog);
            return Uninstaller.Remove(Report.Existing, Log.Write) ? ExitCodes.Ok : ExitCodes.Busy;
        }

        public void Dispose()
        {
            Payload.Dispose();
            try { Directory.Delete(TempDir, true); } catch (Exception) { }
        }
    }
}
