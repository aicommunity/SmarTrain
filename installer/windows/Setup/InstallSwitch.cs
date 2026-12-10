using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Web.Script.Serialization;
using Microsoft.Win32;

namespace SmarTrain.Setup
{
    // Write-ahead backups cover every externally visible switch operation.
    internal sealed class InstallSwitch
    {
        readonly string directory;
        readonly string journal;
        readonly JavaScriptSerializer serializer = new JavaScriptSerializer();
        readonly List<Dictionary<string, object>> files = new List<Dictionary<string, object>>();
        Dictionary<string, object> registry;
        bool committed;

        public InstallSwitch(string programDir)
        {
            directory = Path.Combine(programDir, ".install-switch");
            journal = Path.Combine(directory, "journal.json");
            if (Directory.Exists(directory))
                throw new IOException("Незавершённое переключение установки: " + directory);
            Directory.CreateDirectory(directory);
            Save();
        }

        void Save()
        {
            var value = new Dictionary<string, object> {
                { "files", files }, { "registry", registry }, { "committed", committed }
            };
            string temp = journal + ".tmp";
            using (var stream = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                byte[] bytes = Encoding.UTF8.GetBytes(serializer.Serialize(value));
                stream.Write(bytes, 0, bytes.Length);
                stream.Flush(true);
            }
            if (File.Exists(journal)) File.Replace(temp, journal, null); else File.Move(temp, journal);
        }

        public void TrackFile(string target)
        {
            target = Path.GetFullPath(target);
            if (files.Any(item => string.Equals((string)item["target"], target, StringComparison.OrdinalIgnoreCase))) return;
            if (File.Exists(target) && (File.GetAttributes(target) & FileAttributes.ReparsePoint) != 0)
                throw new IOException("Отказ сохранять резервную копию ссылки: " + target);
            bool existed = File.Exists(target);
            string backup = files.Count.ToString("D4") + ".bak";
            if (existed) File.Copy(target, Path.Combine(directory, backup), false);
            files.Add(new Dictionary<string, object> { { "target", target }, { "backup", backup }, { "existed", existed } });
            Save();
        }

        public void TrackRegistry(InstallRecord record)
        {
            RegistryKey root = record.AllUsers ? Registry.LocalMachine : Registry.CurrentUser;
            string path = Uninstaller.ArpPathFor(record.ArpKeyName);
            var values = new List<Dictionary<string, object>>();
            bool existed;
            using (var key = root.OpenSubKey(path))
            {
                existed = key != null;
                if (key != null)
                    foreach (string name in key.GetValueNames())
                        values.Add(new Dictionary<string, object> { { "name", name }, { "kind", (int)key.GetValueKind(name) },
                            { "value", key.GetValue(name, null, RegistryValueOptions.DoNotExpandEnvironmentNames) } });
            }
            registry = new Dictionary<string, object> { { "all_users", record.AllUsers }, { "path", path },
                { "existed", existed }, { "values", values } };
            Save();
        }

        public void Commit()
        {
            committed = true;
            Save();
            // A cleanup failure after this durable marker must not roll back an active runtime.
            try { Cleanup(); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
        public void Rollback() { Recover(Path.GetDirectoryName(directory)); }

        public static void Recover(string programDir)
        {
            string directory = Path.Combine(programDir, ".install-switch");
            string journal = Path.Combine(directory, "journal.json");
            if (!Directory.Exists(directory)) return;
            if ((File.GetAttributes(directory) & FileAttributes.ReparsePoint) != 0)
                throw new IOException("Каталог резервной копии является ссылкой: " + directory);
            if (!File.Exists(journal)) throw new IOException("Нет журнала восстановления: " + directory);
            var serializer = new JavaScriptSerializer();
            var value = serializer.Deserialize<Dictionary<string, object>>(File.ReadAllText(journal, Encoding.UTF8));
            if (!Convert.ToBoolean(value["committed"]))
            {
                var files = ((System.Collections.IEnumerable)value["files"]).Cast<Dictionary<string, object>>().Reverse();
                foreach (var item in files)
                {
                    string target = (string)item["target"];
                    if (Convert.ToBoolean(item["existed"]))
                    {
                        Directory.CreateDirectory(Path.GetDirectoryName(target));
                        string backup = Path.Combine(directory, Path.GetFileName((string)item["backup"]));
                        string temp = target + ".restore-" + Guid.NewGuid().ToString("N");
                        File.Copy(backup, temp);
                        if (File.Exists(target)) File.Replace(temp, target, null); else File.Move(temp, target);
                    }
                    else if (File.Exists(target)) File.Delete(target);
                }
                var registry = value["registry"] as Dictionary<string, object>;
                if (registry != null)
                {
                    RegistryKey root = Convert.ToBoolean(registry["all_users"]) ? Registry.LocalMachine : Registry.CurrentUser;
                    string path = (string)registry["path"];
                    root.DeleteSubKeyTree(path, false);
                    if (Convert.ToBoolean(registry["existed"]))
                        using (var key = root.CreateSubKey(path))
                            foreach (Dictionary<string, object> entry in (System.Collections.IEnumerable)registry["values"])
                            {
                                var kind = (RegistryValueKind)Convert.ToInt32(entry["kind"]);
                                object data = entry["value"];
                                if (kind == RegistryValueKind.MultiString) data = ((System.Collections.IEnumerable)data).Cast<object>().Select(Convert.ToString).ToArray();
                                if (kind == RegistryValueKind.Binary) data = ((System.Collections.IEnumerable)data).Cast<object>().Select(Convert.ToByte).ToArray();
                                if (kind == RegistryValueKind.DWord) data = Convert.ToInt32(data);
                                if (kind == RegistryValueKind.QWord) data = Convert.ToInt64(data);
                                key.SetValue((string)entry["name"], data, kind);
                            }
                }
            }
            CleanupDirectory(directory);
        }

        void Cleanup() { CleanupDirectory(directory); }
        static void CleanupDirectory(string directory)
        {
            foreach (string file in Directory.GetFiles(directory))
            {
                if ((File.GetAttributes(file) & FileAttributes.ReparsePoint) != 0)
                    throw new IOException("Ссылка в резервной копии: " + file);
                File.Delete(file);
            }
            Directory.Delete(directory);
        }
    }
}
