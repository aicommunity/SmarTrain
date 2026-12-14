using System;
using System.Collections;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using SmarTrain.Setup;

internal static class DpiLayout
{
    static Assembly assembly;
    static object session;
    static string output;
    static readonly List<object> results = new List<object>();
    const BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic;
    static object Create(string name) { return Activator.CreateInstance(assembly.GetType("SmarTrain.Setup." + name), true); }
    static Form Wizard() { return (Form)Activator.CreateInstance(assembly.GetType("SmarTrain.Setup.WizardForm"), new[] { session }); }
    static Form Fallback() { return (Form)Activator.CreateInstance(assembly.GetType("SmarTrain.Setup.FallbackDialog"), new[] { session, (object)string.Join("\r\n", Enumerable.Repeat("VC redist: download failed; choose a checked file. Long diagnostic detail.", 24)) }); }
    static void Pump() { for (int i=0;i<8;i++) { Application.DoEvents(); Thread.Sleep(30); } }
    static IEnumerable<Control> Descendants(Control c) { foreach(Control child in c.Controls) { yield return child; foreach(var nested in Descendants(child)) yield return nested; } }
    static List<string> Check(Form form,bool synthetic)
    {
        var errors = new List<string>();
        foreach(var c in Descendants(form).Where(c => c.Visible && c is ButtonBase))
        {
            // Body overflow is intentionally reachable by scrolling; footer is never scrollable.
            if (!(c.Parent is ScrollableControl && ((ScrollableControl)c.Parent).AutoScroll)
                && !c.Parent.ClientRectangle.Contains(c.Bounds)) errors.Add("clipped-button:" + c.Text);
            if(!synthetic && c.Height < c.GetPreferredSize(new Size(c.Width,0)).Height) errors.Add("short-button:"+c.Text);
        }
        return errors;
    }
    static void Snapshot(Form form,string name,string kind)
    {
        form.PerformLayout();Pump();var errors=Check(form,kind=="synthetic-geometry");
        using(var image=new Bitmap(form.Width,form.Height)) { form.DrawToBitmap(image,new Rectangle(Point.Empty,form.Size));image.Save(Path.Combine(output,name+".png")); }
        results.Add(new {name,kind,dpi=form.DeviceDpi,width=form.Width,height=form.Height,screen=Screen.FromHandle(form.Handle).DeviceName,errors});
        if(errors.Count>0) throw new InvalidOperationException(name+": "+string.Join(", ",errors));
    }
    [STAThread] static int Main(string[] args)
    {
        // An isolated unaware process supplies real 96-DPI widget metrics without
        // changing Windows display settings. It is not a physical 3K/100% monitor.
        bool logical96=args.Length>2 && args[2]=="--logical96";
        if(!logical96) { int? configured=DpiBootstrap.Run(args);if(configured.HasValue)return configured.Value; }
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        output=Path.GetFullPath(args[1]);Directory.CreateDirectory(output);
        try
        {
            assembly=Assembly.LoadFile(Path.GetFullPath(args[0]));
            var options=Create("Options");
            // Unique log, no analysis/install/registration; all page data is a fixture.
            options.GetType().GetField("LogFile").SetValue(options,Path.Combine(output,"fixture.log"));
            session=Activator.CreateInstance(assembly.GetType("SmarTrain.Setup.Session"),new[]{options});
            var report=Create("SystemReport");session.GetType().GetField("Report").SetValue(session,report);
            int monitor=0;
            foreach(var screen in Screen.AllScreens)
            {
                monitor++;
                using(var form=Wizard())
                {
                    form.StartPosition=FormStartPosition.Manual;form.Location=new Point(screen.WorkingArea.Left+25,screen.WorkingArea.Top+25);form.Show();Pump();form.Location=new Point(screen.WorkingArea.Left+25,screen.WorkingArea.Top+25);Pump();
                    foreach(int page in new[]{0,1,2,3,4})
                    {
                        form.GetType().GetMethod("Show",Hidden,null,new[]{typeof(int)},null).Invoke(form,new object[]{page});
                        Snapshot(form,"monitor-"+monitor+"-page-"+page,"native-monitor");
                    }
                    // Real WM_DPICHANGED round trip on the SAME form, preserving entered text.
                    var edit=Descendants(form).OfType<TextBox>().First();edit.Text="C:\\DPI-preserved-text";
                    foreach(var target in Screen.AllScreens)
                    {
                        form.Location=new Point(target.WorkingArea.Left+25,target.WorkingArea.Top+25);Pump();
                        if(edit.Text!="C:\\DPI-preserved-text")throw new Exception("DPI change lost input");
                        Snapshot(form,"transfer-"+monitor+"-"+Array.IndexOf(Screen.AllScreens,target),"native-transfer");
                    }
                    foreach(string method in new[]{"BuildInstallView","PageDone","ShowError","ShowCudaFailure","ShowLongPathFailure"})
                    {
                        var body=(Control)form.GetType().GetField("body",Hidden).GetValue(form);body.Controls.Clear();
                        var action=form.GetType().GetMethod(method,Hidden);
                        action.Invoke(form,action.GetParameters().Length==0?null:new object[]{"Long diagnostic detail: an intentionally verbose environment failure explanation. " + new string('x',500)});
                        Snapshot(form,"monitor-"+monitor+"-"+method,"native-page-fixture");
                    }
                    form.Close();
                }
                using(var form=Fallback())
                {
                    form.StartPosition=FormStartPosition.Manual;form.Location=new Point(screen.WorkingArea.Left+30,screen.WorkingArea.Top+30);form.Show();Pump();form.Location=new Point(screen.WorkingArea.Left+30,screen.WorkingArea.Top+30);Pump();Snapshot(form,"monitor-"+monitor+"-fallback","native-monitor");form.Close();
                }
            }
            foreach(float scale in new[]{1f,1.25f,1.5f,1.75f,2f,2.5f,3f})
            {
                // Geometry stress, not a claim that the OS or physical monitor DPI changed.
                using(var form=Fallback())
                {
                    form.Show();Pump();float ratio=96f*scale/form.DeviceDpi;form.Scale(new SizeF(ratio,ratio));
                    Snapshot(form,"geometry-"+(int)(scale*100),"synthetic-geometry");form.Close();
                }
            }
            return 0;
        }
        catch(Exception e) { File.WriteAllText(Path.Combine(output,"error.txt"),e.ToString());return 1; }
        finally
        {
            File.WriteAllText(Path.Combine(output,"mode.txt"),args.Length>2?args[2]:"native-per-monitor");
            File.WriteAllText(Path.Combine(output,"report.json"),new JavaScriptSerializer().Serialize(results));
            if(session is IDisposable)((IDisposable)session).Dispose();
        }
    }
}
