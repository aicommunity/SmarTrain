using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Pipes;
using System.Security.AccessControl;
using System.Security.Principal;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace SmarTrain.Setup
{
    /// <summary>Stable entry point shared by the console, Learn, docs and uninstall shortcuts.</summary>
    internal static class Program
    {
        const string Title = "SmarTrain";
        const string RuntimeManifestVariable = "SMARTRAIN_RUNTIME_MANIFEST";

        [STAThread]
        static int Main(string[] args)
        {
            int? configuredExit = DpiBootstrap.Run(args);
            if (configuredExit.HasValue) return configuredExit.Value;
            AppContext.SetSwitch("Switch.System.IO.BlockLongPaths", false);
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            string exe = Process.GetCurrentProcess().MainModule.FileName;
            string programDir = Path.GetDirectoryName(exe);
            bool uninstallExe = Path.GetFileNameWithoutExtension(exe).StartsWith("uninstall", StringComparison.OrdinalIgnoreCase);
            string command = args.Length > 0 && !args[0].StartsWith("/") ? args[0].ToLowerInvariant()
                : uninstallExe ? "uninstall" : "console";
            if (command == "uninstall" && (args.Length == 0 || args[0].StartsWith("/"))) args = Prepend("uninstall", args);
            try
            {
                if (command == "uninstall") return Uninstall(exe, programDir, args);
                InstallRecord record = InstallRecord.Load(programDir);
                if (record == null) return Fail("Рядом с launcher.exe не найдена корректная install.json. Запустите восстановление установки.");
                SetManagedRuntimeEnvironment(record);
                string requested = args.Length > 1 ? Expand(args[1], record) : null;
                UserData.Ensure(record, null);
                switch (command)
                {
                    case "console": return LaunchConsole(record, requested);
                    case "learn": Directory.CreateDirectory(requested ?? record.LearnDir); return RunLearningTray(record, requested ?? record.LearnDir);
                    case "docs": return OpenDocs(record);
                    case "doctor": return LaunchConsole(record, requested, doctor: true);
                    default: return Fail("Неизвестная команда: " + command + "\nИспользуйте console, learn, docs, doctor или uninstall.");
                }
            }
            catch (Exception e) { return Fail(e.Message); }
        }

        static string[] Prepend(string first, string[] rest)
        {
            var list = new List<string> { first }; list.AddRange(rest); return list.ToArray();
        }

        static string Expand(string arg, InstallRecord record)
        {
            if (arg.StartsWith("@user", StringComparison.OrdinalIgnoreCase)) return record.ResolveUserDir() + arg.Substring(5);
            return Path.GetFullPath(arg);
        }

        static void SetManagedRuntimeEnvironment(InstallRecord record)
        {
            string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            Environment.SetEnvironmentVariable(RuntimeManifestVariable,
                Path.Combine(record.RuntimeDir, "runtime-manifest.json"), EnvironmentVariableTarget.Process);
            Environment.SetEnvironmentVariable("YOLO_CONFIG_DIR", Path.Combine(local, "SmarTrain", "ultralytics"),
                EnvironmentVariableTarget.Process);
            Environment.SetEnvironmentVariable("YOLO_AUTOINSTALL", "False", EnvironmentVariableTarget.Process);
        }

        static int LaunchConsole(InstallRecord record, string workspace, bool doctor = false)
        {
            string folder = workspace ?? record.WorkspaceDir;
            Directory.CreateDirectory(folder);
            string pythonDir = Path.GetDirectoryName(record.Python);
            string scripts = Path.Combine(pythonDir, "Scripts");
            var psi = new ProcessStartInfo(Environment.GetEnvironmentVariable("ComSpec") ?? "cmd.exe")
            {
                UseShellExecute = false, CreateNoWindow = false, WorkingDirectory = folder,
                Arguments = "/D /K " + Proc.Quote(doctor
                    ? "title SmarTrain diagnostics & echo Сбор диагностики SmarTrain... & smartrain learn doctor"
                    : "title SmarTrain & echo SmarTrain " + record.Version + " — профиль " + record.ComputeProfile +
                      " & echo Рабочая папка указана в приглашении командной строки. & echo Команды: smartrain --help, smartrain deploy, smartrain scan, smartrain train, smartrain analyze, python & echo."),
            };
            Proc.CleanPythonEnv(psi.Environment, record.Python);
            psi.Environment.Remove("PIP_NO_INPUT");
            psi.Environment[RuntimeManifestVariable] = Path.Combine(record.RuntimeDir, "runtime-manifest.json");
            if (doctor) psi.Environment["SMART_TRAIN_LEARN_ROOT"] = record.LearnDir;
            // Do not set SMART_TRAIN_WORKSPACE: `cd` in this persistent shell must select the new workspace.
            Process.Start(psi);
            return 0;
        }

        static int OpenDocs(InstallRecord record)
        {
            string page = Path.Combine(record.DocsDir, "index.html");
            if (!File.Exists(page)) return Fail("Документация не найдена. Запустите восстановление установки.");
            Process.Start(new ProcessStartInfo(page) { UseShellExecute = true });
            return 0;
        }

        static int RunLearningTray(InstallRecord record, string workspace)
        {
            string pipeName = LearnTrayControl.PipeName(record.InstallId, workspace);
            bool created;
            using (var mutex = new Mutex(true, pipeName, out created))
            {
                if (!created)
                {
                    try
                    {
                        using (var pipe = new NamedPipeClientStream(".", pipeName, PipeDirection.Out))
                        {
                            pipe.Connect(2000);
                            using (var writer = new StreamWriter(pipe, Encoding.UTF8, 1024, true)) { writer.WriteLine("open"); writer.Flush(); }
                        }
                        return 0;
                    }
                    catch (Exception e) { return Fail("Учебный помощник запущен, но не ответил: " + e.Message); }
                }

                string logs = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "SmarTrain", "logs");
                Directory.CreateDirectory(logs);
                string logPath = Path.Combine(logs, "learn-launcher.log");
                var start = new ProcessStartInfo(record.Python,
                    Proc.Join(new[] { "-E", "-s", "-m", "smartrain", "learn", "ui", "--root", workspace,
                        "--bind", "127.0.0.1", "--port", "0", "--no-browser", "--launcher-ready" }))
                {
                    UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = workspace,
                    RedirectStandardOutput = true, RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8,
                };
                Proc.CleanPythonEnv(start.Environment, record.Python);
                start.Environment[RuntimeManifestVariable] = Path.Combine(record.RuntimeDir, "runtime-manifest.json");
                start.Environment["PYTHONIOENCODING"] = "utf-8";
                Process process = Process.Start(start);
                if (process == null) return Fail("Не удалось запустить учебный помощник.");
                var startupError = new StringBuilder();
                var logLock = new object();
                Action<string> writeLog = line =>
                {
                    if (line == null) return;
                    lock (logLock) File.AppendAllText(logPath, DateTime.Now.ToString("s") + " " + line + Environment.NewLine, Encoding.UTF8);
                };
                process.ErrorDataReceived += (s, e) => { if (e.Data != null) { lock (startupError) startupError.AppendLine(e.Data); writeLog(e.Data); } };
                process.BeginErrorReadLine();
                string readyLine = null;
                try
                {
                    var read = process.StandardOutput.ReadLineAsync();
                    if (!read.Wait(TimeSpan.FromSeconds(60))) throw new TimeoutException("Сервер не сообщил адрес за 60 секунд.");
                    readyLine = read.Result;
                    if (readyLine == null || !readyLine.StartsWith("SMARTRAIN_LEARN_READY\t", StringComparison.Ordinal))
                    {
                        string error; lock (startupError) error = startupError.ToString();
                        throw new InvalidOperationException(string.IsNullOrWhiteSpace(error) ? "Помощник завершился до запуска страницы." : error.Trim());
                    }
                    string json = readyLine.Substring("SMARTRAIN_LEARN_READY\t".Length);
                    var data = Json.Parse(json);
                    string url = Json.Str(data, "url"), token = Json.Str(data, "token");
                    if (!IsLoopbackUrl(url) || string.IsNullOrWhiteSpace(token))
                        throw new InvalidOperationException("Помощник вернул некорректный адрес или токен.");
                    writeLog("Учебный помощник запущен: " + url + " (instance " + Json.Str(data, "instance_id") + ")");
                    var context = new LearningTrayContext(record, workspace, pipeName, url, token, process, mutex, logPath);
                    context.OpenBrowser();
                    Application.Run(context);
                    return 0;
                }
                catch (Exception e)
                {
                    try { KillTree(process); } catch (Exception) { }
                    writeLog("Ошибка запуска: " + e);
                    return Fail("Не удалось открыть учебный помощник: " + e.Message + "\nЖурнал: " + logPath);
                }
            }
        }

        static bool IsLoopbackUrl(string value)
        {
            Uri uri;
            return Uri.TryCreate(value, UriKind.Absolute, out uri) && uri.Scheme == "http" &&
                (uri.Host == "127.0.0.1" || uri.Host == "localhost") && uri.IsLoopback;
        }

        static void KillTree(Process process)
        {
            if (process == null || process.HasExited) return;
            try
            {
                using (var kill = Process.Start(new ProcessStartInfo("taskkill.exe", "/PID " + process.Id + " /T /F")
                    { UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true, RedirectStandardOutput = true }))
                    if (kill != null) kill.WaitForExit(5000);
            }
            catch (Exception) { try { process.Kill(); } catch (Exception) { } }
        }

        sealed class LearningTrayContext : ApplicationContext
        {
            readonly InstallRecord record; readonly string workspace, pipeName, url, token, logPath;
            readonly Process server; readonly Mutex mutex; readonly NotifyIcon icon; readonly Form dispatcher;

            public LearningTrayContext(InstallRecord rec, string folder, string pipe, string page, string apiToken,
                Process child, Mutex owner, string log)
            {
                record = rec; workspace = folder; pipeName = pipe; url = page; token = apiToken;
                server = child; mutex = owner; logPath = log;
                dispatcher = new Form { ShowInTaskbar = false, ShowIcon = false, Opacity = 0,
                    FormBorderStyle = FormBorderStyle.FixedToolWindow, WindowState = FormWindowState.Minimized };
                dispatcher.Show(); dispatcher.Hide();
                var menu = new ContextMenuStrip();
                menu.Items.Add("Открыть обучение", null, (s, e) => OpenBrowser());
                menu.Items.Add("Открыть папку Learn", null, (s, e) => OpenFolder());
                menu.Items.Add("Остановить задание", null, (s, e) => Post("/api/stop"));
                menu.Items.Add("Открыть журнал", null, (s, e) => OpenLog());
                menu.Items.Add("Сбросить прогресс курса…", null, (s, e) => ResetProgress());
                menu.Items.Add(new ToolStripSeparator());
                menu.Items.Add("Завершить", null, (s, e) => Shutdown());
                string iconPath = Path.Combine(rec.ProgramDir, "smartrain.ico");
                icon = new NotifyIcon { Icon = File.Exists(iconPath) ? new Icon(iconPath) : SystemIcons.Application,
                    Text = "SmarTrain — обучение", ContextMenuStrip = menu, Visible = true };
                icon.DoubleClick += (s, e) => OpenBrowser();
                server.EnableRaisingEvents = true;
                server.Exited += (s, e) => { try { icon.Text = "SmarTrain — помощник остановлен"; } catch (Exception) { }
                    try { dispatcher.BeginInvoke((Action)ExitThread); } catch (InvalidOperationException) { } };
                new Thread(PipeLoop) { IsBackground = true, Name = "SmarTrain tray pipe" }.Start();
            }

            public void OpenBrowser()
            {
                try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
                catch (Exception e) { MessageBox.Show("Не удалось открыть браузер: " + e.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error); }
            }
            void OpenFolder() { try { Process.Start(new ProcessStartInfo("explorer.exe", Proc.Quote(workspace)) { UseShellExecute = false }); } catch (Exception e) { MessageBox.Show(e.Message, Title); } }
            void OpenLog() { try { Process.Start(new ProcessStartInfo(logPath) { UseShellExecute = true }); } catch (Exception e) { MessageBox.Show(e.Message, Title); } }

            void PipeLoop()
            {
                while (!server.HasExited)
                {
                    try
                    {
                        var security = new PipeSecurity();
                        security.SetAccessRuleProtection(true, false);
                        security.AddAccessRule(new PipeAccessRule(WindowsIdentity.GetCurrent().User,
                            PipeAccessRights.FullControl, AccessControlType.Allow));
                        security.AddAccessRule(new PipeAccessRule(new SecurityIdentifier(WellKnownSidType.LocalSystemSid, null),
                            PipeAccessRights.FullControl, AccessControlType.Allow));
                        using (var pipe = new NamedPipeServerStream(pipeName, PipeDirection.In, 1,
                            PipeTransmissionMode.Byte, PipeOptions.Asynchronous, 0, 0, security))
                        {
                            pipe.WaitForConnection();
                            using (var reader = new StreamReader(pipe, Encoding.UTF8))
                            {
                                string command = reader.ReadLine();
                                if (command == "open") dispatcher.BeginInvoke((Action)OpenBrowser);
                                else if (command == "shutdown") dispatcher.BeginInvoke((Action)Shutdown);
                            }
                        }
                    }
                    catch (Exception) { return; }
                }
            }

            void ResetProgress()
            {
                if (MessageBox.Show("Сбросить зачёты, ответы и подсказки во всех профилях курса?\n\n" + workspace
                    + "\n\nПроекты, попытки, результаты и модели сохранятся. Будет создана резервная копия прогресса.",
                    Title, MessageBoxButtons.YesNo, MessageBoxIcon.Warning, MessageBoxDefaultButton.Button2) != DialogResult.Yes) return;
                if (Post("/api/progress/reset", "{\"confirm\":true}"))
                    MessageBox.Show("Прогресс сброшен. Резервная копия находится в папке .smartrain-learn внутри Learn.", Title);
                else
                    MessageBox.Show("Не удалось подтвердить сброс. Проверьте прогресс и дождитесь завершения активного задания.", Title);
            }

            bool Post(string path, string json = "{}")
            {
                try
                {
                    var request = (System.Net.HttpWebRequest)System.Net.WebRequest.Create(url.TrimEnd('/') + path);
                    request.Method = "POST"; request.ContentType = "application/json"; request.Timeout = 3000;
                    request.Headers["X-ST-Token"] = token;
                    request.Headers["Origin"] = new Uri(url).GetLeftPart(UriPartial.Authority);
                    byte[] body = Encoding.UTF8.GetBytes(json); request.ContentLength = body.Length;
                    using (var stream = request.GetRequestStream()) stream.Write(body, 0, body.Length);
                    using (var response = (System.Net.HttpWebResponse)request.GetResponse()) { return (int)response.StatusCode < 300; }
                }
                catch (Exception e) { File.AppendAllText(logPath, DateTime.Now.ToString("s") + " " + e.Message + Environment.NewLine, Encoding.UTF8); return false; }
            }

            void Shutdown()
            {
                Post("/api/session/shutdown");
                if (!server.WaitForExit(10000)) KillTree(server);
                ExitThread();
            }

            protected override void ExitThreadCore()
            {
                if (icon != null) { icon.Visible = false; icon.Dispose(); }
                if (dispatcher != null) dispatcher.Dispose();
                if (server != null && !server.HasExited) KillTree(server);
                if (mutex != null) { try { mutex.ReleaseMutex(); } catch (ApplicationException) { } }
                base.ExitThreadCore();
            }
        }

        static int Uninstall(string exe, string programDir, string[] args)
        {
            bool quiet = Array.Exists(args, a => a.Equals("/quiet", StringComparison.OrdinalIgnoreCase));
            int fromIndex = Array.FindIndex(args, a => a.Equals("/from", StringComparison.OrdinalIgnoreCase));
            string target = fromIndex >= 0 && fromIndex + 1 < args.Length ? args[fromIndex + 1] : programDir;
            InstallRecord record = InstallRecord.Load(target);
            if (record == null) return Fail("Не найдено install.json в " + target);
            string rest = "uninstall /from " + Proc.Quote(target) + (quiet ? " /quiet" : "");
            if (record.AllUsers && !IsAdmin())
            {
                string copy = CopyToTemp(exe);
                try { var elevated = Process.Start(new ProcessStartInfo(copy, rest) { UseShellExecute = true, Verb = "runas" });
                    if (quiet && elevated != null) { elevated.WaitForExit(); return elevated.ExitCode; } return 0; }
                catch (System.ComponentModel.Win32Exception) { return Fail("Для удаления нужны права администратора."); }
            }
            if (exe.StartsWith(target.TrimEnd('\\') + "\\", StringComparison.OrdinalIgnoreCase))
            {
                string copy = CopyToTemp(exe); var child = Process.Start(new ProcessStartInfo(copy, rest) { UseShellExecute = false });
                if (quiet && child != null) { child.WaitForExit(); return child.ExitCode; } return 0;
            }
            if (!quiet && MessageBox.Show("Удалить SmarTrain " + record.Version + "?\n\nРабочие данные и Learn в «" +
                record.ResolveUserDir() + "» останутся.", Title, MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return 5;
            var log = new List<string>(); bool removed = Uninstaller.Remove(record, log.Add); Uninstaller.ScheduleSelfDelete(exe);
            bool onlyLauncherLeft = Directory.Exists(target) && Array.TrueForAll(Directory.GetFileSystemEntries(target),
                f => Array.Exists(new[] { "launcher.exe", "uninstall.exe", InstallRecord.FileName },
                    name => string.Equals(name, Path.GetFileName(f), StringComparison.OrdinalIgnoreCase)));
            if (!removed && onlyLauncherLeft) { Uninstaller.Remove(record, log.Add, false); Uninstaller.ScheduleDirDelete(target); }
            bool ok = !Directory.Exists(target) || (!removed && onlyLauncherLeft);
            if (!quiet) MessageBox.Show(ok ? "SmarTrain удалён. Рабочие данные сохранены." : "Удаление не завершено:\n" + target,
                Title, MessageBoxButtons.OK, ok ? MessageBoxIcon.Information : MessageBoxIcon.Warning);
            return ok ? 0 : 1;
        }

        static string CopyToTemp(string exe)
        {
            string tmp = Path.Combine(Path.GetTempPath(), "smartrain-uninstall-" + Guid.NewGuid().ToString("N").Substring(0, 8) + ".exe");
            File.Copy(exe, tmp, true); return tmp;
        }
        static bool IsAdmin() { return new WindowsPrincipal(WindowsIdentity.GetCurrent()).IsInRole(WindowsBuiltInRole.Administrator); }
        static int Fail(string message) { MessageBox.Show(message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error); return 1; }
    }
}
