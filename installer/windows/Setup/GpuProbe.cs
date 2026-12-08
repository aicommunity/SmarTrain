using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Web.Script.Serialization;
using System.Management;

namespace SmarTrain.Setup
{
    /// <summary>Isolated, time-bounded GPU detection. This process does not require Python or CUDA Toolkit.</summary>
    internal static class GpuProbe
    {
        [StructLayout(LayoutKind.Sequential)]
        struct MemoryInfo { public ulong Total; public ulong Free; public ulong Used; }

        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl, EntryPoint = "nvmlInit_v2")]
        static extern int Init();
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl, EntryPoint = "nvmlShutdown")]
        static extern int Shutdown();
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl, EntryPoint = "nvmlDeviceGetCount_v2")]
        static extern int GetCount(out uint count);
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl, EntryPoint = "nvmlDeviceGetHandleByIndex_v2")]
        static extern int GetHandle(uint index, out IntPtr device);
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl, EntryPoint = "nvmlDeviceGetName")]
        static extern int GetName(IntPtr device, StringBuilder name, uint length);
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl, EntryPoint = "nvmlDeviceGetCudaComputeCapability")]
        static extern int GetCapability(IntPtr device, out int major, out int minor);
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl, EntryPoint = "nvmlDeviceGetMemoryInfo")]
        static extern int GetMemory(IntPtr device, out MemoryInfo memory);
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl, EntryPoint = "nvmlSystemGetDriverVersion")]
        static extern int GetDriverVersion(StringBuilder version, uint length);

        public static int RunProbeProcess()
        {
            try
            {
                WriteJson(Probe());
                return 0;
            }
            catch (Exception e)
            {
                WriteJson(new Dictionary<string, object>
                {
                    { "cuda_supported", false }, { "recommended_profile", "cpu" },
                    { "summary", "Не удалось проверить NVIDIA GPU: " + e.Message },
                    { "adapters", new List<object>() }, { "diagnostics", new[] { e.ToString() } },
                });
                return 0;
            }
        }

        static void WriteJson(object value)
        {
            using (var stream = Console.OpenStandardOutput())
            using (var writer = new StreamWriter(stream, new UTF8Encoding(false)))
            {
                writer.WriteLine(new JavaScriptSerializer().Serialize(value));
                writer.Flush();
            }
        }

        public static Dictionary<string, object> RunIsolated(Action<string> log)
        {
            string exe = Process.GetCurrentProcess().MainModule.FileName;
            var start = new ProcessStartInfo(exe, "/internal-gpu-probe")
            {
                UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8,
            };
            foreach (string variable in Proc.PythonVars) start.EnvironmentVariables.Remove(variable);
            using (var process = Process.Start(start))
            {
                if (process == null) throw new InvalidOperationException("Не удалось запустить GPU probe.");
                var error = process.StandardError.ReadToEndAsync();
                var output = process.StandardOutput.ReadToEndAsync();
                if (!process.WaitForExit(10000))
                {
                    try { process.Kill(); } catch { }
                    throw new TimeoutException("Анализ GPU превысил 10 секунд и был остановлен.");
                }
                process.WaitForExit();
                string text = output.Result.Trim();
                if (process.ExitCode != 0 || text.Length == 0)
                    throw new InvalidDataException("GPU probe завершился без результата: " + error.Result);
                var result = Json.Parse(text);
                if (log != null) log("GPU probe: " + Json.Str(result, "summary"));
                return new Dictionary<string, object>(result);
            }
        }

        static Dictionary<string, object> Probe()
        {
            var diagnostics = new List<string>();
            var adapters = new List<object>();
            try
            {
                using (var searcher = new ManagementObjectSearcher("SELECT Name FROM Win32_VideoController"))
                using (var items = searcher.Get())
                    foreach (ManagementObject item in items)
                    {
                        string name = Convert.ToString(item["Name"]);
                        if (!string.IsNullOrWhiteSpace(name))
                            adapters.Add(new Dictionary<string, object> { { "name", name }, { "nvidia", name.IndexOf("NVIDIA", StringComparison.OrdinalIgnoreCase) >= 0 } });
                        item.Dispose();
                    }
            }
            catch (Exception e) { diagnostics.Add("WMI: " + e.Message); }

            var nvidia = new List<object>();
            string driver = "";
            bool nvmlReady = false;
            try
            {
                if (Init() == 0)
                {
                    nvmlReady = true;
                    var driverText = new StringBuilder(96);
                    if (GetDriverVersion(driverText, (uint)driverText.Capacity) == 0) driver = driverText.ToString();
                    uint count;
                    if (GetCount(out count) != 0) diagnostics.Add("NVML не вернул число NVIDIA-устройств.");
                    else
                        for (uint i = 0; i < count; i++)
                        {
                            IntPtr device;
                            if (GetHandle(i, out device) != 0) { diagnostics.Add("NVML не открыл устройство " + i + "."); continue; }
                            var name = new StringBuilder(128);
                            int major, minor;
                            var item = new Dictionary<string, object>();
                            if (GetName(device, name, (uint)name.Capacity) == 0) item["name"] = name.ToString();
                            bool hasCapability = GetCapability(device, out major, out minor) == 0;
                            if (hasCapability) item["compute_capability"] = major + "." + minor;
                            MemoryInfo memory;
                            if (GetMemory(device, out memory) == 0) item["memory_mib"] = (long)(memory.Total / (1024UL * 1024UL));
                            item["driver_version"] = driver;
                            item["nvidia"] = true;
                            item["cuda_capable"] = hasCapability && (major > 7 || major == 7 && minor >= 5);
                            nvidia.Add(item);
                        }
                }
                else diagnostics.Add("NVML не инициализировался; драйвер NVIDIA может отсутствовать или быть недоступен.");
            }
            catch (DllNotFoundException e) { diagnostics.Add("NVML не найден: " + e.Message); }
            catch (EntryPointNotFoundException e) { diagnostics.Add("NVML не предоставляет необходимые сведения о CUDA: " + e.Message); }
            catch (Exception e) { diagnostics.Add("NVML: " + e.Message); }
            finally { if (nvmlReady) try { Shutdown(); } catch { } }

            if (!string.IsNullOrEmpty(driver))
            {
                // nvidia-smi is optional diagnostics; NVML remains the source of compute capability.
                int rc;
                string smi = Proc.Capture("nvidia-smi", new[] { "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits" }, 3000, out rc);
                if (rc != 0 || smi == null) diagnostics.Add("nvidia-smi не удалось прочитать; версия драйвера получена через NVML.");
            }

            Version parsed;
            bool driverOk = Version.TryParse(driver, out parsed) && parsed >= new Version(570, 65);
            bool capable = nvidia.OfType<Dictionary<string, object>>().Any(x => x.ContainsKey("cuda_capable") && Convert.ToBoolean(x["cuda_capable"]));
            bool supported = nvidia.Count > 0 && driverOk && capable;
            string reason = supported ? "Обнаружена NVIDIA с compute capability ≥ 7.5 и драйвером " + driver + "."
                : nvidia.Count == 0 ? (adapters.Any(x => Convert.ToBoolean(((Dictionary<string, object>)x)["nvidia"]))
                    ? "NVIDIA найдена, но NVML не предоставил сведения об устройстве; рекомендуется CPU."
                    : "Совместимая NVIDIA GPU не найдена; AMD и Intel используют CPU.")
                : !driverOk ? "Драйвер NVIDIA " + (driver.Length == 0 ? "не определён" : driver) + "; CUDA требует не ниже 570.65."
                : "Compute capability NVIDIA ниже 7.5 или не определена; рекомендуется CPU.";
            return new Dictionary<string, object>
            {
                { "cuda_supported", supported }, { "recommended_profile", supported ? "cuda" : "cpu" },
                { "driver_version", driver }, { "summary", reason }, { "adapters", adapters },
                { "nvidia_devices", nvidia }, { "diagnostics", diagnostics.ToArray() },
            };
        }
    }
}
