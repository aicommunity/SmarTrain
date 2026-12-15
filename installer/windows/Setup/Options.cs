using System;
using System.Collections.Generic;
using System.Text;

namespace SmarTrain.Setup
{
    /// <summary>
    /// Параметры командной строки установщика:
    ///   /quiet                     без окон (массовая установка)
    ///   /passive                   только окно хода установки (используется при повторном запуске с правами)
    ///   /mode=own|existing         свой Python (по умолчанию) или существующий
    ///   /python=путь\python.exe    какой существующий Python использовать
    ///   /dir=путь                  папка программы
    ///   /workspace=путь            основной workspace
    ///   /learn=путь                папка проектов Learn
    ///   /allusers                  для всех пользователей (нужны права администратора)
    ///   /compute=auto|cpu|cuda     профиль вычислений
    ///   /desktop-main=0|1          ярлык SmarTrain на рабочем столе
    ///   /desktop-learn=0|1          ярлык обучения на рабочем столе
    ///   /source=папка              локальный Full-комплект для Lite
    ///   /mirror=адрес|папка        зеркало частей артефактов
    ///   /log=файл                  журнал
    ///   /startmenu=папка           (для проверки) куда класть ярлыки меню «Пуск»
    ///   /noarp                     (для проверки) не регистрировать в «Программах и компонентах»
    /// </summary>
    internal sealed class Options
    {
        public bool Quiet;
        public bool Passive;
        public string Action = "install";
        public bool ActionSpecified;
        public string Mode;              // null — выбрать в мастере (в тихом режиме — own)
        public string Python;
        public string Compute = "auto";
        public string Dir;
        public string UserDir;
        public string WorkspaceDir;
        public string LearnDir;
        public bool AllUsers;
        public bool AllUsersSpecified;
        public bool Desktop;
        public bool DesktopMain;
        public bool DesktopLearn;
        public bool ResetProgress;
        public string ResetRoot;
        public bool DesktopMainSpecified;
        public bool DesktopLearnSpecified;
        public bool VsCode = true;
        public string Mirror;
        public string Source;
        public bool FallbackFull;
        public string LogFile;
        public string StartMenu;
        public string ArpKeyName = InstallRecord.DefaultArpKeyName;
        public bool NoArp;
        public readonly List<string> Errors = new List<string>();

        public static Options Parse(string[] args)
        {
            var o = new Options();
            foreach (string raw in args)
            {
                string a = raw.Trim();
                if (a.Length == 0) continue;
                if (a[0] == '-') a = "/" + a.TrimStart('-');
                string key = a, value = null;
                int eq = a.IndexOf('=');
                if (eq > 0) { key = a.Substring(0, eq); value = a.Substring(eq + 1).Trim('"'); }
                switch (key.ToLowerInvariant())
                {
                    case "/quiet": case "/q": case "/s": o.Quiet = true; break;
                    case "/passive": o.Passive = true; break;
                    case "/action":
                        if (value == "install" || value == "repair" || value == "modify" || value == "uninstall")
                        { o.Action = value; o.ActionSpecified = true; }
                        else o.Errors.Add("/action: нужно install, repair, modify или uninstall");
                        break;
                    case "/mode":
                        if (value == "own" || value == "existing") o.Mode = value;
                        else o.Errors.Add("/mode: нужно own или existing");
                        break;
                    case "/python": o.Python = value; break;
                    case "/compute":
                        if (value == "auto" || value == "cpu" || value == "cuda") o.Compute = value;
                        else o.Errors.Add("/compute: нужно auto, cpu или cuda");
                        break;
                    case "/dir": o.Dir = value; break;
                    case "/user": o.UserDir = value; break;
                    case "/workspace": o.WorkspaceDir = value; break;
                    case "/learn": o.LearnDir = value; break;
                    case "/allusers": o.AllUsers = true; o.AllUsersSpecified = true; break;
                    case "/desktop": o.Desktop = value != "0"; o.DesktopMain = o.Desktop; o.DesktopLearn = o.Desktop;
                        o.DesktopMainSpecified = o.DesktopLearnSpecified = true; break;
                    case "/desktop-main": o.DesktopMain = value != "0"; o.DesktopMainSpecified = true; break;
                    case "/reset-root": o.ResetRoot = value; break;
                    case "/reset-progress": o.ResetProgress = value == "1"; break;
                    case "/desktop-learn": o.DesktopLearn = value != "0"; o.DesktopLearnSpecified = true; break;
                    case "/vscode": o.VsCode = value != "0"; break;
                    case "/mirror": o.Mirror = value; break;
                    case "/source": o.Source = value; break;
                    case "/fallback": o.FallbackFull = value == "full"; break;
                    case "/log": o.LogFile = value; break;
                    case "/startmenu": o.StartMenu = value; break;
                    case "/arpkey":
                        if (Uninstaller.IsValidArpKeyName(value)) o.ArpKeyName = value;
                        else o.Errors.Add("/arpkey: недопустимое имя ключа реестра");
                        break;
                    case "/noarp": o.NoArp = true; break;
                    case "/?": case "/help": o.Errors.Add("help"); break;
                    default: o.Errors.Add("Неизвестный параметр: " + raw); break;
                }
            }
            return o;
        }

        /// <summary>Те же выбранные параметры — для повторного запуска (с правами, полным установщиком).</summary>
        public string ToArgs(bool quiet, bool passive)
        {
            var sb = new List<string>();
            sb.Add("/action=" + Action);
            if (quiet) sb.Add("/quiet");
            else if (passive) sb.Add("/passive");
            if (Mode != null) sb.Add("/mode=" + Mode);
            if (!string.IsNullOrEmpty(Python)) sb.Add("/python=" + Python);
            sb.Add("/compute=" + Compute);
            if (!string.IsNullOrEmpty(Dir)) sb.Add("/dir=" + Dir);
            if (!string.IsNullOrEmpty(UserDir)) sb.Add("/user=" + UserDir);
            if (!string.IsNullOrEmpty(WorkspaceDir)) sb.Add("/workspace=" + WorkspaceDir);
            if (!string.IsNullOrEmpty(LearnDir)) sb.Add("/learn=" + LearnDir);
            if (AllUsers) sb.Add("/allusers");
            sb.Add("/desktop-main=" + (DesktopMain ? "1" : "0"));
            if (ResetProgress) sb.Add("/reset-progress=1");
            if (ResetProgress && !string.IsNullOrEmpty(ResetRoot)) sb.Add("/reset-root=" + ResetRoot);
            sb.Add("/desktop-learn=" + (DesktopLearn ? "1" : "0"));
            if (!string.IsNullOrEmpty(Source)) sb.Add("/source=" + Source);
            if (!string.IsNullOrEmpty(Mirror)) sb.Add("/mirror=" + Mirror);
            if (!string.IsNullOrEmpty(LogFile)) sb.Add("/log=" + LogFile);
            if (!string.IsNullOrEmpty(StartMenu)) sb.Add("/startmenu=" + StartMenu);
            if (!string.Equals(ArpKeyName, InstallRecord.DefaultArpKeyName, StringComparison.Ordinal)) sb.Add("/arpkey=" + ArpKeyName);
            if (NoArp) sb.Add("/noarp");
            return Proc.Join(sb);
        }

        public const string Help =
            "SmarTrainSetup-<version>-x64-full.exe | SmarTrainSetup-<version>-x64-lite.exe\n" +
            "  [/quiet | /passive] [/action=install|repair|modify|uninstall]\n" +
            "  [/mode=own|existing] [/python=<python.exe>] [/compute=auto|cpu|cuda]\n" +
            "  [/dir=<path>] [/workspace=<path>] [/learn=<path>] [/allusers]\n" +
            "  [/desktop-main=0|1] [/desktop-learn=0|1] [/source=<Full-folder>] [/mirror=<path-or-URL>] [/log=<path>]\n\n" +
            "Коды возврата: 0 готово, 1 ошибка, 2 параметры, 3 артефакты, 4 Python, 5 отмена,\n" +
            "6 нужны права администратора, 7 CUDA/runtime validation, 8 мало места, 9 заняты процессы, 3010 нужна перезагрузка.";
    }

    internal static class ExitCodes
    {
        public const int Ok = 0, Error = 1, BadArgs = 2, DownloadFailed = 3, NoPython = 4,
            Cancelled = 5, NeedAdmin = 6, CudaFailed = 7, DiskFull = 8, Busy = 9, RebootRequired = 3010;
    }

    /// <summary>Журнал установки: файл + обработчик для окна.</summary>
    internal sealed class Log
    {
        readonly object sync = new object();
        public string Path { get; private set; }
        public event Action<string> Line;

        public Log(string path)
        {
            Path = path;
            try
            {
                System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path));
                System.IO.File.WriteAllText(path, "", new UTF8Encoding(false));
            }
            catch (Exception) { Path = null; }
        }

        public void Write(string text)
        {
            string line = DateTime.Now.ToString("HH:mm:ss") + "  " + text;
            lock (sync)
            {
                if (Path != null)
                {
                    try { System.IO.File.AppendAllText(Path, line + "\r\n", Encoding.UTF8); }
                    catch (Exception) { }
                }
            }
            var h = Line;
            if (h != null) h(text);
        }

        public void CopyTo(string path)
        {
            try { if (Path != null) System.IO.File.Copy(Path, path, true); } catch (Exception) { }
        }
    }
}
