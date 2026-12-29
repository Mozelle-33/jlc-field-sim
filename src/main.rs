use std::io::Write;
use std::process::ExitCode;

use fieldsim::gerber::{draw_gerber, read_drill};
use fieldsim::stack::{Dielectric, Options, Stack};

const HELP: &str = "用法（开发中，目前只有核对用的命令）：
  fieldsim gerber 文件 x0 y0 x1 y1 像素大小 输出.pgm   把一层铜画成图片，单位毫米，图片第一行是最小的 y
  fieldsim drill 文件                                  列出钻孔：直径 x y，槽孔再加另一头的 x y
  fieldsim stack 层名,层名,... 厚度:介电常数:损耗,...  列出竖直网格";

fn main() -> ExitCode {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match run(&a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("出错：{e}");
            ExitCode::FAILURE
        }
    }
}

fn run(a: &[String]) -> Result<(), String> {
    let read = |p: &str| std::fs::read(p).map(|b| String::from_utf8_lossy(&b).into_owned()).map_err(|e| format!("读不了 {p}：{e}"));
    let num = |s: &str| s.parse::<f64>().map_err(|_| format!("{s} 不是数字"));
    match a.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["gerber", file, x0, y0, x1, y1, px, out] => {
            let b = draw_gerber(&read(file)?, [num(x0)?, num(y0)?, num(x1)?, num(y1)?], num(px)?)?;
            let mut f = std::fs::File::create(out).map_err(|e| format!("写不了 {out}：{e}"))?;
            let mut buf = format!("P5\n{} {}\n255\n", b.w, b.h).into_bytes();
            buf.extend(b.data.iter().map(|&v| if v { 255 } else { 0 }));
            f.write_all(&buf).map_err(|e| format!("写不了 {out}：{e}"))
        }
        ["drill", file] => {
            for h in read_drill(&read(file)?)? {
                match h.to {
                    Some(q) => println!("{} {} {} {} {}", h.d, h.x, h.y, q.0, q.1),
                    None => println!("{} {} {}", h.d, h.x, h.y),
                }
            }
            Ok(())
        }
        ["stack", names, diel] => {
            let d = diel
                .split(',')
                .map(|s| match s.split(':').collect::<Vec<_>>()[..] {
                    [t, e, l] => Ok(Dielectric { thickness: num(t)?, er: num(e)?, tan: num(l)? }),
                    _ => Err(format!("介质要写成 厚度:介电常数:损耗，而不是 {s}")),
                })
                .collect::<Result<Vec<_>, String>>()?;
            let s = Stack::new(&names.split(',').collect::<Vec<_>>(), &d, &Options::default())?;
            for c in &s.copper {
                println!("铜 {} {} {}", c.name, c.bottom, c.top);
            }
            for k in 0..s.eps.len() {
                println!("{:.12} {:.12} {:.12} {:.12e}", s.z[k], s.z[k + 1], s.eps[k], s.sigma[k]);
            }
            Ok(())
        }
        _ => Err(format!("看不懂的命令\n{HELP}")),
    }
}
