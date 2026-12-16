using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using Microsoft.Win32;
using Microsoft.Win32.SafeHandles;
using System.Windows.Forms;

namespace SmarTrain.Setup
{
    internal sealed class InsufficientSpaceException : Exception
    {
        public InsufficientSpaceException(string message) : base(message) { }
    }

    internal sealed class RuntimeValidationException : Exception
    {
        public readonly string Profile;
        public RuntimeValidationException(string profile, string message) : base(message) { Profile = profile; }
    }

    /// <summary>Choices collected by the installer wizard.</summary>
    internal sealed class InstallPlan
    {
        public bool OwnPython = true;
        public PythonInfo Existing;
        public string ProgramDir;
        public string UserDir;
        public string WorkspaceDir;
        public string LearnDir;
        public string ComputeProfile = "cpu";
        public bool AllUsers;
        public bool DesktopMain;
        public bool DesktopLearn;
        public bool ResetProgress;
        public string ResetRoot;
        public string ResetMessage;
        public string VsCode;
        public string ArpKeyName = InstallRecord.DefaultArpKeyName;
        public string StartMenuOverride;
        public bool RegisterArp = true;
        public bool Quiet;

        public static string DefaultProgramDir(bool allUsers)
        {
            return allUsers
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "SmarTrain")
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Programs\SmarTrain");
        }
    }

    /// <summary>
    /// Installs into a new versioned runtime and changes install.json only after offline package and runtime
    /// validation succeeds. User Workspace and Learn folders are deliberately outside the program tree.
    /// Adapted from VirtualComputer/installer/windows/Setup/Engine.cs (MIT; see THIRD_PARTY_NOTICES.md).
    /// </summary>
    internal sealed class Engine
    {
        readonly Payload payload;
        readonly ArtifactSource source;
        readonly Log log;
        public event Action<int, string> Progress;

        public Engine(Payload payload, ArtifactSource source, Log log)
        { this.payload = payload; this.source = source; this.log = log; }

        internal static bool SameDirectory(string left, string right)
        {
            if (string.IsNullOrWhiteSpace(left) || string.IsNullOrWhiteSpace(right)) return false;
            try { return string.Equals(Path.GetFullPath(left).TrimEnd('\\', '/'),
                Path.GetFullPath(right).TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase); }
            catch (Exception) { return false; }
        }

        void Step(int percent, string text)
        {
            log.Write("== " + text);
            var handler = Progress;
            if (handler != null) handler(percent, text);
        }

        InstallSwitch switchTransaction;

        public InstallRecord Run(InstallPlan plan, InstallRecord existing, CancellationToken cancel)
        {
            string normalized = Path.GetFullPath(plan.ProgramDir).TrimEnd('\\').ToUpperInvariant();
            string key;
            using (var hash = SHA256.Create()) key = BitConverter.ToString(hash.ComputeHash(Encoding.UTF8.GetBytes(normalized))).Replace("-", "");
            using (var mutex = new Mutex(false, @"Global\SmarTrain.Setup." + key))
            {
                bool acquired;
                try { acquired = mutex.WaitOne(0); } catch (AbandonedMutexException) { acquired = true; }
                if (!acquired) throw new IOException("Для этой папки уже выполняется установка SmarTrain.");
                try { return RunCore(plan, existing, cancel); }
                finally { mutex.ReleaseMutex(); }
            }
        }

        InstallRecord RunCore(InstallPlan plan, InstallRecord existing, CancellationToken cancel)
        {
            if (plan.ComputeProfile != "cpu" && plan.ComputeProfile != "cuda")
                throw new InvalidOperationException("Неизвестный профиль вычислений: " + plan.ComputeProfile);
            string dir = Path.GetFullPath(plan.ProgramDir);
            InstallSwitch.Recover(dir);
            existing = InstallRecord.Load(dir) ?? existing;
            if (existing != null && !SameDirectory(dir, existing.ProgramDir))
                throw new InvalidOperationException("Найденная установка находится в другой папке. Выберите её каталог или отдельный пустой каталог.");
            string userRoot = string.IsNullOrWhiteSpace(plan.UserDir)
                ? InstallRecord.DefaultUserDir() : Path.GetFullPath(plan.UserDir);
            string plannedWorkspace = string.IsNullOrWhiteSpace(plan.WorkspaceDir)
                ? Path.Combine(userRoot, "Workspace") : plan.WorkspaceDir;
            string plannedLearn = string.IsNullOrWhiteSpace(plan.LearnDir)
                ? Path.Combine(userRoot, "Learn") : plan.LearnDir;
            UserData.ValidateLocations(dir, plannedWorkspace, plannedLearn);
            if (Directory.Exists(dir) && (existing == null && Directory.EnumerateFileSystemEntries(dir).Any()))
                throw new InvalidOperationException("Каталог программы не пуст и не принадлежит найденной SmarTrain-установке: " + dir);

            var selected = payload.ArtifactsFor(plan.ComputeProfile)
                .Where(a => plan.OwnPython || a.Kind != "python").ToList();
            var pythonArtifact = selected.FirstOrDefault(a => a.Kind == "python");
            var modelArtifact = selected.FirstOrDefault(a => a.Kind == "model");
            var docsArtifact = selected.FirstOrDefault(a => a.Kind == "documentation");
            var toolsArtifact = selected.FirstOrDefault(a => a.Kind == "runtime-tools");
            var redistArtifact = selected.FirstOrDefault(a => a.Kind == "prerequisite");
            if (modelArtifact == null || docsArtifact == null || toolsArtifact == null || redistArtifact == null)
                throw new InvalidDataException("Манифест не содержит обязательные модель, документацию, runtime-проверку или prerequisite.");

            string runtimeId = DateTime.UtcNow.ToString("yyyyMMddTHHmmss") + "-" + Guid.NewGuid().ToString("N").Substring(0, 8);
            string runtime = Path.Combine(dir, "r", runtimeId);
            bool runtimeCreated = false;
            bool committed = false;
            string stagedDocs = Path.Combine(dir, ".docs-" + runtimeId);
            string newDocs = null;
            string previousDocs = existing == null ? null : existing.DocsDir;
            var previousShortcuts = existing == null ? new List<string>() : new List<string>(existing.Shortcuts ?? new List<string>());
            string previousStartMenu = existing == null ? null : existing.StartMenuDir;
            InstallRecord record = null;
            try
            {
                Directory.CreateDirectory(dir);
                Directory.CreateDirectory(runtime);
                runtimeCreated = true;
                Step(3, "Подготовка нового профиля " + plan.ComputeProfile.ToUpperInvariant());

                string payloadDir = Path.Combine(runtime, ".payload");
                Directory.CreateDirectory(payloadDir);
                string wheels = Path.Combine(runtime, "wheelhouse");
                Directory.CreateDirectory(wheels);
                foreach (var artifact in selected.Where(a => a.Kind == "wheel"))
                {
                    cancel.ThrowIfCancellationRequested();
                    Step(5, "Подготовка пакета " + artifact.File);
                    source.Get(artifact, wheels, null, cancel);
                }

                string python;
                string pythonw = "";
                string basePython = "";
                if (plan.OwnPython)
                {
                    if (pythonArtifact == null) throw new InvalidDataException("В комплекте нет переносимого CPython.");
                    Step(10, "Распаковка переносимого CPython " + payload.PythonVersion);
                    string archive = source.Get(pythonArtifact, payloadDir, null, cancel);
                    string pythonDir = Path.Combine(runtime, "python");
                    int count = TarGz.Extract(archive, pythonDir, "python/");
                    log.Write("Распаковано элементов Python: " + count);
                    python = Path.Combine(pythonDir, "python.exe");
                    pythonw = Path.Combine(pythonDir, "pythonw.exe");
                    if (!File.Exists(python)) throw new InvalidDataException("В архиве CPython не найден python.exe.");
                }
                else
                {
                    if (plan.Existing == null || !plan.Existing.Suitable)
                        throw new InvalidOperationException("Выбранный системный Python не прошёл проверку совместимости.");
                    basePython = Path.GetFullPath(plan.Existing.Exe);
                    Step(10, "Создание изолированного окружения CPython 3.13");
                    int venv = Proc.Run(basePython, new[] { "-E", "-X", "utf8", "-s", "-m", "venv", Path.Combine(runtime, "env") }, runtime, log.Write,
                        5 * 60 * 1000, basePython, null, cancel);
                    if (venv != 0) throw new InvalidOperationException("Не удалось создать отдельное окружение Python (код " + venv + ").");
                    python = Path.Combine(runtime, "env", "Scripts", "python.exe");
                    pythonw = Path.Combine(runtime, "env", "Scripts", "pythonw.exe");
                    if (!File.Exists(python)) throw new InvalidDataException("После создания venv не найден python.exe.");
                }
                cancel.ThrowIfCancellationRequested();

                var runtimeTools = source.Get(toolsArtifact, payloadDir, null, cancel);
                string toolsDir = Path.Combine(runtime, "tools");
                ExtractZip(runtimeTools, toolsDir);
                string lockPath = Path.Combine(toolsDir, payload.LockFile(plan.ComputeProfile));
                var lockInfo = Json.Obj(payload.Profile(plan.ComputeProfile), "lock");
                if (!File.Exists(lockPath) || !string.Equals(Downloader.Sha256(lockPath), Json.Str(lockInfo, "sha256"), StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Lock-файл профиля не совпадает с манифестом.");

                Step(25, "Проверка системного Visual C++ Runtime");
                if (!HasVCRedist(log.Write))
                {
                    string redist = source.Get(redistArtifact, payloadDir, null, cancel);
                    EnsureVCRedist(redist, cancel);
                }

                Step(28, "Установка закреплённых пакетов офлайн");
                int pip = Proc.Run(python, new[] { "-E", "-X", "utf8", "-s", "-m", "pip", "install", "--no-index", "--find-links", wheels,
                    "--require-hashes", "--disable-pip-version-check", "-r", lockPath }, runtime, log.Write, 90 * 60 * 1000, python, null, cancel);
                if (pip != 0) throw new InvalidOperationException("Установка пакетов из локального wheelhouse завершилась с кодом " + pip + ".");


                Artifact smartrainWheel = selected.FirstOrDefault(a => a.Kind == "wheel" && a.File.StartsWith("smartrain-", StringComparison.OrdinalIgnoreCase));
                if (smartrainWheel == null) throw new InvalidDataException("В манифесте отсутствует wheel SmarTrain.");
                string appWheel = source.Get(smartrainWheel, payloadDir, null, cancel);
                int appRc = Proc.Run(python, new[] { "-E", "-X", "utf8", "-s", "-m", "pip", "install", "--no-index", "--no-deps", appWheel }, runtime, log.Write,
                    5 * 60 * 1000, python, null, cancel);
                if (appRc != 0) throw new InvalidOperationException("Не удалось установить SmarTrain из комплекта (код " + appRc + ").");

                int check = Proc.Run(python, new[] { "-E", "-X", "utf8", "-s", "-m", "pip", "check" }, runtime, log.Write,
                    5 * 60 * 1000, python, null, cancel);
                if (check != 0) throw new InvalidOperationException("pip check обнаружил несовместимые пакеты (код " + check + ").");

                Step(78, "Подготовка checkpoint и документации");
                string modelPath = source.Get(modelArtifact, payloadDir, null, cancel);
                string bundledModel = Path.Combine(runtime, "assets", "models", modelArtifact.File);
                Directory.CreateDirectory(Path.GetDirectoryName(bundledModel));
                File.Copy(modelPath, bundledModel, true);
                string docsZip = source.Get(docsArtifact, payloadDir, null, cancel);
                ExtractZip(docsZip, stagedDocs);

                string runtimeManifest = Path.Combine(runtime, "runtime-manifest.json");
                WriteRuntimeManifest(runtimeManifest, runtime, plan.ComputeProfile, modelArtifact.File,
                    payload.BuildId, payload.Version);
                string validation = Path.Combine(runtime, "runtime-validation.json");
                Step(82, "Проверка установленного runtime и модели");
                var environment = new Dictionary<string, string> { { "SMARTRAIN_RUNTIME_MANIFEST", runtimeManifest } };
                int validationRc = Proc.Run(python, new[] { "-E", "-X", "utf8", "-s", Path.Combine(toolsDir, "runtime_validation.py"),
                    "--profile", plan.ComputeProfile, "--lock", lockPath, "--manifest", runtimeManifest, "--output", validation },
                    runtime, log.Write, 45 * 60 * 1000, python, environment, cancel);
                if (validationRc != 0)
                    throw new RuntimeValidationException(plan.ComputeProfile,
                        "Проверка нового runtime не пройдена. Текущая SmarTrain-установка оставлена без изменений. "
                        + ValidationFailureSummary(validation, validationRc));
                cancel.ThrowIfCancellationRequested();

                if (existing != null) CloseExistingLearn(existing, plan.Quiet, cancel);
                Step(91, "Удаление временных файлов установки");
                if (Directory.Exists(wheels)) Directory.Delete(wheels, true);
                if (Directory.Exists(payloadDir)) Directory.Delete(payloadDir, true);
                Step(94, "Переключение на проверенный runtime");
                switchTransaction = new InstallSwitch(dir);
                foreach (string filename in new[] { "launcher.exe", "uninstall.exe", "smartrain.ico", "install.json" })
                    switchTransaction.TrackFile(Path.Combine(dir, filename));
                WriteEmbedded("launcher.exe", Path.Combine(dir, "launcher.exe"));
                WriteEmbedded("launcher.exe", Path.Combine(dir, "uninstall.exe"));
                WriteEmbedded("app.ico", Path.Combine(dir, "smartrain.ico"));
                newDocs = Path.Combine(dir, "docs", runtimeId);
                Directory.CreateDirectory(Path.GetDirectoryName(newDocs));
                if (Directory.Exists(newDocs)) throw new IOException("Каталог документации версии уже существует: " + newDocs);
                Directory.Move(stagedDocs, newDocs);

                record = existing == null ? new InstallRecord() : existing.Copy();
                record.Version = payload.Version;
                record.BuildId = payload.BuildId;
                record.Mode = plan.OwnPython ? "own" : "existing";
                record.ProgramDir = dir;
                record.RuntimeId = runtimeId;
                record.RuntimeDir = runtime;
                record.Python = python;
                record.Pythonw = pythonw;
                record.BasePython = basePython;
                record.ComputeProfile = plan.ComputeProfile;
                record.LockSha256 = Json.Str(lockInfo, "sha256");
                record.UserDir = plan.UserDir ?? "";
                record.WorkspacePath = plan.WorkspaceDir ?? "";
                record.LearnPath = plan.LearnDir ?? "";
                record.AllUsers = plan.AllUsers;
                record.ArpKeyName = plan.ArpKeyName;
                record.RegisteredArp = plan.RegisterArp;
                record.DocsPath = newDocs;
                record.DesktopMain = plan.DesktopMain;
                record.DesktopLearn = plan.DesktopLearn;
                record.InstalledAt = DateTime.Now.ToString("s");
                record.LastValidation = validation;

                if (!plan.AllUsers || !string.IsNullOrWhiteSpace(plan.WorkspaceDir) || !string.IsNullOrWhiteSpace(plan.LearnDir))
                    UserData.Ensure(record, log.Write, runtimeManifest);
                CreateShortcuts(record, plan);
                if (plan.RegisterArp) RegisterArp(record);
                record.Save(); // Atomic active-runtime pointer update: the commit point.
                switchTransaction.Commit();
                committed = true;

                try
                {
                    if (existing != null && !string.IsNullOrWhiteSpace(existing.RuntimeDir) &&
                        !SameDirectory(existing.RuntimeDir, runtime)) DeleteOwnedRuntime(existing.RuntimeDir, dir);
                    if (!string.IsNullOrWhiteSpace(previousDocs) && !SameDirectory(previousDocs, newDocs))
                        DeleteOwnedDocs(previousDocs, dir);
                    foreach (string oldShortcut in previousShortcuts)
                        if (!record.Shortcuts.Contains(oldShortcut, StringComparer.OrdinalIgnoreCase))
                            try { if (File.Exists(oldShortcut)) File.Delete(oldShortcut); }
                            catch (Exception e) { log.Write("Не удалось удалить прежний ярлык " + oldShortcut + ": " + e.Message); }
                    if (!string.IsNullOrWhiteSpace(previousStartMenu) &&
                        !string.Equals(previousStartMenu, record.StartMenuDir, StringComparison.OrdinalIgnoreCase))
                        try { if (Directory.Exists(previousStartMenu) && Directory.GetFileSystemEntries(previousStartMenu).Length == 0) Directory.Delete(previousStartMenu); }
                        catch (Exception e) { log.Write("Не удалось удалить прежнюю пустую папку меню «Пуск»: " + e.Message); }
                }
                catch (Exception e) { log.Write("Новый runtime активен; старую версию пока не удалось очистить: " + e.Message); }
                if (plan.ResetProgress)
                {
                    // After commit only. A reset failure must not roll back a working installation.
                    plan.ResetMessage = "Сброс не подтверждён. Закройте Learn и проверьте прогресс в браузере.";
                    try
                    {
                        if (!string.IsNullOrEmpty(plan.ResetRoot) && !SameDirectory(plan.ResetRoot, record.LearnDir))
                            throw new InvalidOperationException("Папка Learn изменилась. Сброс отменён.");
                        int reset = Proc.Run(python, new[] { "-I", "-X", "utf8", "-m", "smartrain.services.learn.reset",
                            "--root", record.LearnDir, "--confirm" }, runtime, log.Write, 60000, python);
                        if (reset == 0) plan.ResetMessage = "Курс готов к прохождению с начала. Учебные проекты сохранены.";
                    }
                    catch (Exception e) { log.Write("Ошибка сброса прогресса Learn. " + e.Message); }
                    log.Write(plan.ResetMessage);
                }
                Step(100, plan.ResetMessage ?? "Установка завершена. Пользовательские данные сохранены.");
                return record;
            }
            catch
            {
                log.Write("Новый runtime не активирован; выполняю очистку только созданных временных файлов.");
                if (!committed)
                {
                    if (switchTransaction != null) switchTransaction.Rollback();
                    try { if (runtimeCreated && Directory.Exists(runtime)) DeleteOwnedRuntime(runtime, dir); }
                    catch (Exception e) { log.Write("Не удалось очистить новый runtime: " + e.Message); }
                    try { if (newDocs != null && Directory.Exists(newDocs)) DeleteOwnedDocs(newDocs, dir); }
                    catch (Exception e) { log.Write("Не удалось очистить новую документацию: " + e.Message); }
                }
                try { if (Directory.Exists(stagedDocs)) Directory.Delete(stagedDocs, true); } catch (IOException) { }
                throw;
            }
        }

        static string ValidationFailureSummary(string reportPath, int exitCode)
        {
            try
            {
                var report = Json.Parse(File.ReadAllText(reportPath, Encoding.UTF8));
                var failures = Json.List(report, "checks").Where(check => !Json.Bool(check, "ok"))
                    .Select(check => Json.Str(check, "name") + ": " + Json.Str(check, "detail"))
                    .Take(5).ToList();
                return failures.Count == 0 ? "Код проверки: " + exitCode + "." : string.Join(Environment.NewLine, failures);
            }
            catch (Exception e) { return "Код проверки: " + exitCode + "; не удалось прочитать отчёт: " + e.Message; }
        }

        void CloseExistingLearn(InstallRecord existing, bool quiet, CancellationToken cancel)
        {
            if (!LearnTrayControl.IsRunning(existing.LauncherExe)) return;
            if (!quiet && MessageBox.Show("Открыт учебный помощник. Его нужно закрыть перед обновлением. Продолжить?",
                "SmarTrain", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes)
                throw new OperationCanceledException("Обновление отменено пользователем.");
            bool sent = false;
            DateTime until = DateTime.UtcNow.AddSeconds(5);
            while (DateTime.UtcNow < until && !sent)
            {
                cancel.ThrowIfCancellationRequested();
                sent = LearnTrayControl.Send(existing.InstallId, existing.LearnDir, "shutdown", 400);
                if (!sent) Thread.Sleep(100);
            }
            if (!sent || !LearnTrayControl.WaitForExit(existing.LauncherExe, 10000))
                throw new InvalidOperationException("Не удалось завершить учебный помощник. Закройте его через значок в трее и повторите обновление.");
        }

        // Keep in sync with installer/payload.toml: never downgrade a newer v14 runtime.
        internal static bool VCRedistMeetsMinimum(bool installed, string value)
        {
            Version version;
            return installed && Version.TryParse((value ?? "").TrimStart('v', 'V'), out version)
                && version >= new Version(14, 44, 35211, 0);
        }

        internal static bool HasVCRedist(Action<string> log)
        {
            foreach (var view in new[] { RegistryView.Registry64, RegistryView.Registry32 })
            {
                try
                {
                    using (var hive = RegistryKey.OpenBaseKey(RegistryHive.LocalMachine, view))
                    using (var key = hive.OpenSubKey(@"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"))
                    {
                        if (key == null) continue;
                        string version = Convert.ToString(key.GetValue("Version", ""));
                        if (string.IsNullOrWhiteSpace(version))
                            version = string.Join(".", new[] { "Major", "Minor", "Bld", "Rbld" }
                                .Select(name => Convert.ToString(key.GetValue(name, 0))));
                        if (!VCRedistMeetsMinimum(Convert.ToInt32(key.GetValue("Installed", 0)) == 1, version)) continue;
                        if (log != null) log("Microsoft Visual C++ Runtime x64 " + version + " уже установлен; файл redist не требуется.");
                        return true;
                    }
                }
                catch (Exception e) { if (log != null) log("Не удалось прочитать состояние Visual C++ Runtime: " + e.Message); }
            }
            return false;
        }

        void EnsureVCRedist(string path, CancellationToken cancel)
        {
            if (HasVCRedist(log.Write)) return;
            cancel.ThrowIfCancellationRequested();
            log.Write("Устанавливаю Microsoft Visual C++ Redistributable x64 с запросом UAC.");
            var psi = new ProcessStartInfo(path, "/install /quiet /norestart") { UseShellExecute = true, Verb = "runas", WorkingDirectory = Path.GetDirectoryName(path) };
            using (var process = Process.Start(psi))
            {
                if (process == null) throw new InvalidOperationException("Не удалось запустить установщик Visual C++ Runtime.");
                var timer = Stopwatch.StartNew();
                try
                {
                    while (!process.WaitForExit(250))
                    {
                        cancel.ThrowIfCancellationRequested();
                        if (timer.ElapsedMilliseconds < 5 * 60 * 1000) continue;
                        Proc.KillTree(process);
                        throw new TimeoutException("Установка Visual C++ Runtime превысила 5 минут.");
                    }
                }
                catch (OperationCanceledException) { Proc.KillTree(process); throw; }
                if (process.ExitCode != 0 && process.ExitCode != 3010)
                    throw new InvalidOperationException("Visual C++ Redistributable завершился с кодом " + process.ExitCode + ".");
                if (process.ExitCode == 3010) log.Write("Visual C++ Runtime сообщил, что может потребоваться перезагрузка Windows.");
            }
        }

        static void ExtractZip(string archive, string destination)
        {
            string root = Path.GetFullPath(destination).TrimEnd('\\') + "\\";
            Directory.CreateDirectory(root);
            using (var file = File.OpenRead(archive))
            using (var zip = new ZipArchive(file, ZipArchiveMode.Read))
            {
                foreach (var entry in zip.Entries)
                {
                    if (string.IsNullOrEmpty(entry.Name)) continue;
                    ArtifactPart.ValidateRelative(entry.FullName);
                    string target = Path.GetFullPath(Path.Combine(root, entry.FullName.Replace('/', '\\')));
                    if (!target.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("Путь в архиве выходит за каталог назначения: " + entry.FullName);
                    Directory.CreateDirectory(Path.GetDirectoryName(target));
                    using (var input = entry.Open())
                    using (var output = File.Create(target)) input.CopyTo(output, 1 << 20);
                }
            }
        }

        static void WriteRuntimeManifest(string path, string runtime, string profile, string model,
                                         string buildId, string version)
        {
            var modelMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                { { model, "assets/models/" + model } };
            var data = new Dictionary<string, object>
            {
                { "schema_version", 1 }, { "product", "SmarTrain" }, { "product_version", version },
                { "build_id", buildId }, { "runtime_root", Path.GetFullPath(runtime) },
                { "compute_profile", profile }, { "models", modelMap },
            };
            string temporary = path + ".tmp";
            File.WriteAllText(temporary, Json.Pretty(new System.Web.Script.Serialization.JavaScriptSerializer().Serialize(data)), new UTF8Encoding(false));
            if (File.Exists(path)) File.Replace(temporary, path, null); else File.Move(temporary, path);
        }

        static void WriteEmbedded(string name, string target)
        {
            var assembly = Assembly.GetExecutingAssembly();
            using (var input = assembly.GetManifestResourceStream(name))
            {
                if (input == null) throw new FileNotFoundException("В установщике отсутствует ресурс " + name);
                Directory.CreateDirectory(Path.GetDirectoryName(target));
                string temp = target + ".new";
                using (var output = File.Create(temp)) input.CopyTo(output, 1 << 20);
                if (File.Exists(target))
                {
                    string backup = target + ".previous";
                    try { File.Replace(temp, target, backup, true); }
                    finally { try { if (File.Exists(backup)) File.Delete(backup); } catch (IOException) { } }
                }
                else File.Move(temp, target);
            }
        }

        static void DeleteOwnedRuntime(string runtime, string programDir)
        {
            string root = Path.GetFullPath(Path.Combine(programDir, "r")).TrimEnd('\\') + "\\";
            string full = Path.GetFullPath(runtime).TrimEnd('\\') + "\\";
            if (!full.StartsWith(root, StringComparison.OrdinalIgnoreCase) || !Directory.Exists(full)) return;
            var info = new DirectoryInfo(full);
            if ((info.Attributes & FileAttributes.ReparsePoint) != 0) throw new IOException("Отказ удалять runtime через ссылку/junction: " + full);
            DeleteTreeWithoutFollowingLinks(full);
        }

        static void DeleteOwnedDocs(string docs, string programDir)
        {
            string root = Path.GetFullPath(Path.Combine(programDir, "docs")).TrimEnd('\\') + "\\";
            string full = Path.GetFullPath(docs).TrimEnd('\\') + "\\";
            if (!full.StartsWith(root, StringComparison.OrdinalIgnoreCase) || !Directory.Exists(full)) return;
            var info = new DirectoryInfo(full);
            if ((info.Attributes & FileAttributes.ReparsePoint) != 0) throw new IOException("Отказ удалять документацию через ссылку/junction: " + full);
            DeleteTreeWithoutFollowingLinks(full);
        }

        static void DeleteTreeWithoutFollowingLinks(string directory)
        {
            foreach (string file in Directory.GetFiles(directory))
            {
                if ((File.GetAttributes(file) & FileAttributes.ReparsePoint) == 0)
                    File.SetAttributes(file, FileAttributes.Normal);
                File.Delete(file);
            }
            foreach (string child in Directory.GetDirectories(directory))
            {
                if ((File.GetAttributes(child) & FileAttributes.ReparsePoint) != 0)
                    Directory.Delete(child, false);
                else DeleteTreeWithoutFollowingLinks(child);
            }
            Directory.Delete(directory, false);
        }

        void CreateShortcuts(InstallRecord record, InstallPlan plan)
        {
            string programs = plan.StartMenuOverride ?? Environment.GetFolderPath(
                plan.AllUsers ? Environment.SpecialFolder.CommonPrograms : Environment.SpecialFolder.Programs);
            string menu = Path.Combine(programs, "SmarTrain");
            Directory.CreateDirectory(menu);
            record.StartMenuDir = menu;
            record.Shortcuts = new List<string>();
            string learn = plan.AllUsers && plan.LearnDir == null ? "@user\\Learn" : record.LearnDir;
            CreateShortcut(record, menu, "SmarTrain.lnk", "console", "Консоль SmarTrain");
            CreateShortcut(record, menu, "SmarTrain — Обучение.lnk", "learn " + Proc.Quote(learn), "Учебный помощник SmarTrain");
            CreateShortcut(record, menu, "SmarTrain — Документация.lnk", "docs", "Документация SmarTrain");
            CreateShortcut(record, menu, "Удалить SmarTrain.lnk", "uninstall", "Удалить SmarTrain");
            if (plan.DesktopMain)
            {
                string desktop = plan.AllUsers ? Environment.GetFolderPath(Environment.SpecialFolder.CommonDesktopDirectory)
                    : Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                if (plan.StartMenuOverride != null) desktop = Path.Combine(plan.StartMenuOverride, "Desktop");
                CreateShortcut(record, desktop, "SmarTrain.lnk", "console", "Командная строка SmarTrain");
            }
            if (plan.DesktopLearn)
            {
                string desktop = plan.AllUsers ? Environment.GetFolderPath(Environment.SpecialFolder.CommonDesktopDirectory)
                    : Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                if (plan.StartMenuOverride != null) desktop = Path.Combine(plan.StartMenuOverride, "Desktop");
                CreateShortcut(record, desktop, "SmarTrain — Обучение.lnk", "learn " + Proc.Quote(learn), "Обучение SmarTrain");
            }
        }

        void CreateShortcut(InstallRecord record, string folder, string name, string args, string description)
        {
            string path = Path.Combine(folder, name);
            if (switchTransaction != null) switchTransaction.TrackFile(path);
            Directory.CreateDirectory(folder);
            Type type = Type.GetTypeFromProgID("WScript.Shell");
            if (type == null) throw new InvalidOperationException("Не удалось создать ярлыки Windows через WScript.Shell.");
            dynamic shell = Activator.CreateInstance(type);
            try
            {
                dynamic shortcut = shell.CreateShortcut(path);
                shortcut.TargetPath = record.LauncherExe;
                shortcut.Arguments = args;
                shortcut.WorkingDirectory = record.ProgramDir;
                shortcut.Description = description;
                string icon = Path.Combine(record.ProgramDir, "smartrain.ico");
                if (File.Exists(icon)) shortcut.IconLocation = icon + ",0";
                shortcut.Save();
                System.Runtime.InteropServices.Marshal.FinalReleaseComObject(shortcut);
            }
            finally { System.Runtime.InteropServices.Marshal.FinalReleaseComObject(shell); }
            record.Shortcuts.Add(path);
            log.Write("Ярлык: " + path);
        }

        void RegisterArp(InstallRecord record)
        {
            if (switchTransaction != null) switchTransaction.TrackRegistry(record);
            RegistryKey root = record.AllUsers ? Registry.LocalMachine : Registry.CurrentUser;
            using (var key = root.CreateSubKey(Uninstaller.ArpPathFor(record.ArpKeyName)))
            {
                key.SetValue("DisplayName", "SmarTrain");
                key.SetValue("DisplayVersion", record.Version);
                key.SetValue("Publisher", "SmarTrain");
                key.SetValue("InstallLocation", record.ProgramDir);
                key.SetValue("DisplayIcon", Path.Combine(record.ProgramDir, "smartrain.ico"));
                key.SetValue("UninstallString", Proc.Quote(record.UninstallExe));
                key.SetValue("QuietUninstallString", Proc.Quote(record.UninstallExe) + " /quiet");
                key.SetValue("URLInfoAbout", "https://github.com/aicommunity/SmarTrain");
                key.SetValue("InstallDate", DateTime.Now.ToString("yyyyMMdd"));
                key.SetValue("NoModify", 0, RegistryValueKind.DWord);
                key.SetValue("NoRepair", 0, RegistryValueKind.DWord);
            }
        }
    }
}
