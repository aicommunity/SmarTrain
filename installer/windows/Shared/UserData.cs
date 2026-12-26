using System;
using System.IO;

namespace SmarTrain.Setup
{
    /// <summary>Creates per-user workspace roots without replacing any existing user files.</summary>
    internal static class UserData
    {
        public static void Ensure(InstallRecord record, Action<string> log, string runtimeManifestPath = null)
        {
            ValidateLocations(record.ProgramDir, record.WorkspaceDir, record.LearnDir);
            string root = record.ResolveUserDir();
            Directory.CreateDirectory(root);
            Directory.CreateDirectory(record.WorkspaceDir);
            Directory.CreateDirectory(record.LearnDir);

            string runtimeManifest = runtimeManifestPath ?? Environment.GetEnvironmentVariable("SMARTRAIN_RUNTIME_MANIFEST");
            if (!string.IsNullOrWhiteSpace(runtimeManifest) && File.Exists(runtimeManifest))
            {
                string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                string settingsDir = Path.Combine(local, "SmarTrain", "ultralytics");
                // YOLO_CONFIG_DIR is a parent directory. Respect both the pinned
                // runtime's layout and pre-existing flat settings.
                string settings = Path.Combine(settingsDir, "Ultralytics", "settings.json");
                if (!File.Exists(settings) && !File.Exists(Path.Combine(settingsDir, "settings.json")))
                {
                    var environment = new System.Collections.Generic.Dictionary<string, string>
                    {
                        { "SMARTRAIN_RUNTIME_MANIFEST", runtimeManifest },
                        { "YOLO_CONFIG_DIR", settingsDir },
                        { "YOLO_AUTOINSTALL", "False" },
                    };
                    int settingsRc = Proc.Run(record.Python, new[] { "-E", "-X", "utf8", "-s", "-c",
                        "from smartrain.core.training.managed_model_resolver import configure_managed_runtime; configure_managed_runtime()" },
                        record.WorkspaceDir, log, 5 * 60 * 1000, record.Python, environment);
                    if (settingsRc != 0) throw new InvalidOperationException(
                        "Не удалось подготовить безопасные настройки Ultralytics для пользователя (код " + settingsRc + ").");
                }
            }

            // deploy is explicitly idempotent and only creates missing workspace files/directories.
            var deployEnvironment = new System.Collections.Generic.Dictionary<string, string>();
            if (!string.IsNullOrWhiteSpace(runtimeManifest))
                deployEnvironment["SMARTRAIN_RUNTIME_MANIFEST"] = runtimeManifest;
            int rc = Proc.Run(record.Python, new[] { "-E", "-X", "utf8", "-s", "-m", "smartrain",
                "deploy", record.WorkspaceDir }, record.WorkspaceDir, log, 5 * 60 * 1000, record.Python, deployEnvironment);
            if (rc != 0) throw new InvalidOperationException("smartrain deploy завершился с кодом " + rc);
        }

        public static void ValidateLocations(string program, string workspace, string learn)
        {
            if (Overlaps(program, workspace) || Overlaps(program, learn) || Overlaps(workspace, learn))
                throw new InvalidOperationException("Каталоги программы, Workspace и Learn не должны совпадать или содержать друг друга.");
        }

        static bool Overlaps(string left, string right)
        {
            string a = Path.GetFullPath(left).TrimEnd('\\', '/');
            string b = Path.GetFullPath(right).TrimEnd('\\', '/');
            return SameOrParent(a, b) || SameOrParent(b, a);
        }

        static bool SameOrParent(string parent, string child)
        {
            return string.Equals(parent, child, StringComparison.OrdinalIgnoreCase) ||
                child.StartsWith(parent + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
        }
    }
}
