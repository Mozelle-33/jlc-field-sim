//! 读取 Gerber（RS-274X）和钻孔（Excellon）文件，画成铜皮位图。
//!
//! 遇到不认识的指令直接报错，不会悄悄跳过，否则铜皮会画错而没人知道。

use std::collections::HashMap;
use std::f64::consts::TAU;

type Result<T> = std::result::Result<T, String>;

/// 像素 (j, i) 的中心在 (x0 + i*px, y0 + j*px)，行号随 y 增大
#[derive(Clone, Debug, PartialEq)]
pub struct Bitmap {
    pub x0: f64,
    pub y0: f64,
    pub px: f64,
    pub w: usize,
    pub h: usize,
    pub data: Vec<bool>,
}

impl Bitmap {
    /// `win` 是 (x0, y0, x1, y1)
    pub fn new(win: [f64; 4], px: f64) -> Self {
        let n = |a: f64, b: f64| ((b - a) / px).round_ties_even().max(0.0) as usize + 1;
        let (w, h) = (n(win[0], win[2]), n(win[1], win[3]));
        Self { x0: win[0], y0: win[1], px, w, h, data: vec![false; w * h] }
    }

    /// 一行里 [a, b]（单位是像素）之间的像素
    fn span(&mut self, j: usize, a: f64, b: f64, on: bool) {
        let (a, b) = (a.ceil().max(0.0), b.floor().min(self.w as f64 - 1.0));
        if a <= b {
            self.data[j * self.w + a as usize..=j * self.w + b as usize].fill(on);
        }
    }

    fn rows(&self, lo: f64, hi: f64) -> std::ops::Range<usize> {
        let (lo, hi) = (lo.ceil().max(0.0), hi.floor().min(self.h as f64 - 1.0));
        if lo <= hi { lo as usize..hi as usize + 1 } else { 0..0 }
    }

    pub fn polygon(&mut self, pts: &[(f64, f64)], on: bool) {
        if pts.len() < 3 {
            return;
        }
        let p: Vec<_> = pts.iter().map(|q| ((q.0 - self.x0) / self.px, (q.1 - self.y0) / self.px)).collect();
        let (lo, hi) = p.iter().fold((f64::MAX, f64::MIN), |m, q| (m.0.min(q.1), m.1.max(q.1)));
        let rows = self.rows(lo, hi);
        // 每条边只登记到它经过的行，大块铺铜的边很多，逐行全查会很慢
        let mut cross = vec![Vec::new(); rows.len()];
        for (k, a) in p.iter().enumerate() {
            let b = p[(k + 1) % p.len()];
            let (a, b) = if a.1 <= b.1 { (*a, b) } else { (b, *a) };
            for j in self.rows(a.1, b.1) {
                let y = j as f64;
                if a.1 <= y && y < b.1 {
                    cross[j - rows.start].push(a.0 + (y - a.1) * (b.0 - a.0) / (b.1 - a.1));
                }
            }
        }
        for (x, j) in cross.iter_mut().zip(rows) {
            x.sort_by(f64::total_cmp);
            for c in x.chunks_exact(2) {
                self.span(j, c[0], c[1], on);
            }
        }
    }

    pub fn disc(&mut self, x: f64, y: f64, r: f64, on: bool) {
        let (a, b, r) = ((x - self.x0) / self.px, (y - self.y0) / self.px, r / self.px);
        for j in self.rows(b - r, b + r) {
            let d = (r * r - (j as f64 - b).powi(2)).max(0.0).sqrt();
            self.span(j, a - d, a + d, on);
        }
    }

    pub fn stroke(&mut self, p: (f64, f64), q: (f64, f64), w: f64, round: bool, on: bool) {
        let len = (q.0 - p.0).hypot(q.1 - p.1);
        if len > 0.0 {
            let (nx, ny) = (-(q.1 - p.1) / len * w / 2.0, (q.0 - p.0) / len * w / 2.0);
            self.polygon(&[(p.0 + nx, p.1 + ny), (q.0 + nx, q.1 + ny), (q.0 - nx, q.1 - ny), (p.0 - nx, p.1 - ny)], on);
        }
        if round {
            self.disc(p.0, p.1, w / 2.0, on);
            self.disc(q.0, q.1, w / 2.0, on);
        }
    }
}

/// 孔径宏里的算式：数字、$n、加减乘除和括号
struct Expr<'a> {
    s: &'a [u8],
    i: usize,
    vars: &'a HashMap<usize, f64>,
}

impl Expr<'_> {
    fn eval(s: &str, vars: &HashMap<usize, f64>) -> Result<f64> {
        let mut e = Expr { s: s.as_bytes(), i: 0, vars };
        let v = e.sum();
        match v {
            Some(v) if e.peek().is_none() && v.is_finite() => Ok(v),
            _ => Err(format!("孔径宏里有不认识的算式：{s}")),
        }
    }
    fn peek(&mut self) -> Option<u8> {
        while self.s.get(self.i).is_some_and(u8::is_ascii_whitespace) {
            self.i += 1;
        }
        self.s.get(self.i).copied()
    }
    fn sum(&mut self) -> Option<f64> {
        let mut v = self.product()?;
        while let Some(c @ (b'+' | b'-')) = self.peek() {
            self.i += 1;
            let r = self.product()?;
            v = if c == b'+' { v + r } else { v - r };
        }
        Some(v)
    }
    fn product(&mut self) -> Option<f64> {
        let mut v = self.atom()?;
        while let Some(c @ (b'x' | b'X' | b'/')) = self.peek() {
            self.i += 1;
            let r = self.atom()?;
            v = if c == b'/' { v / r } else { v * r };
        }
        Some(v)
    }
    fn atom(&mut self) -> Option<f64> {
        let c = self.peek()?;
        match c {
            b'-' | b'+' => {
                self.i += 1;
                let v = self.atom()?;
                Some(if c == b'-' { -v } else { v })
            }
            b'(' => {
                self.i += 1;
                let v = self.sum()?;
                (self.peek()? == b')').then(|| self.i += 1)?;
                Some(v)
            }
            b'$' => {
                self.i += 1;
                let n = self.digits(false).parse().ok()?;
                Some(self.vars.get(&n).copied().unwrap_or(0.0)) // 标准规定没给的参数当 0
            }
            _ => self.digits(true).parse().ok(),
        }
    }
    fn digits(&mut self, dot: bool) -> &str {
        let a = self.i;
        while self.s.get(self.i).is_some_and(|c| c.is_ascii_digit() || (dot && *c == b'.')) {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[a..self.i]).unwrap_or("")
    }
}

/// 展开后的图形，坐标相对孔径中心，单位毫米
#[derive(Clone, Debug)]
enum Shape {
    Disc { x: f64, y: f64, r: f64, on: bool },
    Poly { pts: Vec<(f64, f64)>, on: bool },
}

#[derive(Clone, Debug)]
struct Aperture {
    shapes: Vec<Shape>,
    /// 圆形孔径的直径，画线用
    round: Option<f64>,
}

impl Aperture {
    fn flash(&self, b: &mut Bitmap, x: f64, y: f64, dark: bool) {
        // 有挖空的宏先单独画好再盖上去，挖空只作用于它自己
        if self.shapes.iter().any(|s| matches!(s, Shape::Disc { on: false, .. } | Shape::Poly { on: false, .. })) {
            let r = self.reach();
            let near = |v: f64, o: f64, up: bool| {
                let q = (v - o) / b.px;
                o + if up { q.ceil() } else { q.floor() } * b.px
            };
            let win = [near(x - r, b.x0, false), near(y - r, b.y0, false), near(x + r, b.x0, true), near(y + r, b.y0, true)];
            let mut t = Bitmap::new(win, b.px);
            self.paint(&mut t, x, y, true);
            let (di, dj) = (((t.x0 - b.x0) / b.px).round() as i64, ((t.y0 - b.y0) / b.px).round() as i64);
            for (k, _) in t.data.iter().enumerate().filter(|(_, v)| **v) {
                let (i, j) = ((k % t.w) as i64 + di, (k / t.w) as i64 + dj);
                if (0..b.w as i64).contains(&i) && (0..b.h as i64).contains(&j) {
                    b.data[j as usize * b.w + i as usize] = dark;
                }
            }
        } else {
            self.paint(b, x, y, dark);
        }
    }
    fn paint(&self, b: &mut Bitmap, x: f64, y: f64, dark: bool) {
        for s in &self.shapes {
            match s {
                Shape::Disc { x: u, y: v, r, on } => b.disc(x + u, y + v, *r, *on == dark),
                Shape::Poly { pts, on } => b.polygon(&pts.iter().map(|p| (x + p.0, y + p.1)).collect::<Vec<_>>(), *on == dark),
            }
        }
    }
    fn reach(&self) -> f64 {
        self.shapes.iter().fold(0.0, |m: f64, s| match s {
            Shape::Disc { x, y, r, .. } => m.max(x.hypot(*y) + r),
            Shape::Poly { pts, .. } => pts.iter().fold(m, |m, p| m.max(p.0.hypot(p.1))),
        })
    }
}

fn turn((x, y): (f64, f64), deg: f64) -> (f64, f64) {
    let (s, c) = deg.to_radians().sin_cos();
    (x * c - y * s, x * s + y * c)
}

fn rect(cx: f64, cy: f64, w: f64, h: f64, deg: f64) -> Vec<(f64, f64)> {
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(i, j)| turn((cx + i * w / 2.0, cy + j * h / 2.0), deg)).to_vec()
}

fn regular(cx: f64, cy: f64, d: f64, n: usize, deg: f64, own: f64) -> Vec<(f64, f64)> {
    (0..n).map(|k| turn((cx + d / 2.0 * (own.to_radians() + TAU * k as f64 / n as f64).cos(), cy + d / 2.0 * (own.to_radians() + TAU * k as f64 / n as f64).sin()), deg)).collect()
}

fn standard(kind: &str, v: &[f64], unit: f64) -> Result<Aperture> {
    let need = |lo: usize, hi: usize| {
        if v.len() < lo || v.len() > hi { Err(format!("孔径 {kind} 的参数个数是 {}，不支持（可能是带孔的焊盘）", v.len())) } else { Ok(()) }
    };
    let m: Vec<f64> = v.iter().map(|a| a * unit).collect();
    let poly = |pts| Shape::Poly { pts, on: true };
    let disc = |x, y, r| Shape::Disc { x, y, r, on: true };
    let shapes = match kind {
        "C" => {
            need(1, 1)?;
            return Ok(Aperture { shapes: vec![disc(0.0, 0.0, m[0] / 2.0)], round: Some(m[0]) });
        }
        "R" => {
            need(2, 2)?;
            vec![poly(rect(0.0, 0.0, m[0], m[1], 0.0))]
        }
        "O" => {
            need(2, 2)?;
            let (w, h, r) = (m[0], m[1], m[0].min(m[1]) / 2.0);
            let (a, b) = ((w / 2.0 - r).max(0.0), (h / 2.0 - r).max(0.0));
            vec![poly(rect(0.0, 0.0, if a > 0.0 { 2.0 * a } else { w }, if a > 0.0 { h } else { 2.0 * b }, 0.0)), disc(-a, -b, r), disc(a, b, r)]
        }
        "P" => {
            need(2, 3)?;
            vec![poly(regular(0.0, 0.0, m[0], v[1] as usize, 0.0, v.get(2).copied().unwrap_or(0.0)))]
        }
        _ => return Err(format!("不支持的孔径 {kind}")),
    };
    Ok(Aperture { shapes, round: None })
}

fn from_macro(body: &[String], v: &[f64], unit: f64) -> Result<Aperture> {
    let mut vars: HashMap<usize, f64> = v.iter().enumerate().map(|(i, a)| (i + 1, *a)).collect();
    let mut shapes = Vec::new();
    for st in body {
        if let Some((l, r)) = st.strip_prefix('$').and_then(|s| s.split_once('=')) {
            let n = l.trim().parse().map_err(|_| format!("孔径宏里有不认识的变量：{st}"))?;
            let r = Expr::eval(r, &vars)?;
            vars.insert(n, r);
            continue;
        }
        let n = st.split(',').map(|e| Expr::eval(e, &vars)).collect::<Result<Vec<_>>>()?;
        let get = |i: usize| n.get(i).copied().ok_or_else(|| format!("孔径宏的参数不够：{st}"));
        let or0 = |i: usize| n.get(i).copied().unwrap_or(0.0);
        let on = get(1)? != 0.0;
        match n[0] as i64 {
            1 => {
                let (x, y) = turn((get(3)? * unit, get(4)? * unit), or0(5));
                shapes.push(Shape::Disc { x, y, r: get(2)? * unit / 2.0, on });
            }
            4 => {
                let c = get(2)? as usize;
                let deg = or0(5 + 2 * c);
                let pts = (0..=c).map(|i| Ok(turn((get(3 + 2 * i)? * unit, get(4 + 2 * i)? * unit), deg))).collect::<Result<_>>()?;
                shapes.push(Shape::Poly { pts, on });
            }
            5 => shapes.push(Shape::Poly { pts: regular(get(3)? * unit, get(4)? * unit, get(5)? * unit, get(2)? as usize, or0(6), 0.0), on }),
            20 => {
                let (w, a, b) = (get(2)? * unit, (get(3)? * unit, get(4)? * unit), (get(5)? * unit, get(6)? * unit));
                let len = (b.0 - a.0).hypot(b.1 - a.1);
                if len > 0.0 {
                    let (x, y) = (-(b.1 - a.1) / len * w / 2.0, (b.0 - a.0) / len * w / 2.0);
                    let deg = or0(7);
                    shapes.push(Shape::Poly { pts: [(a.0 + x, a.1 + y), (b.0 + x, b.1 + y), (b.0 - x, b.1 - y), (a.0 - x, a.1 - y)].map(|p| turn(p, deg)).to_vec(), on });
                }
            }
            21 => shapes.push(Shape::Poly { pts: rect(get(4)? * unit, get(5)? * unit, get(2)? * unit, get(3)? * unit, or0(6)), on }),
            c => return Err(format!("不支持的孔径宏图元 {c}")),
        }
    }
    Ok(Aperture { shapes, round: None })
}

/// 把 "G01X10Y-5D01" 拆成 [('G', "01"), ('X', "10"), ...]
fn words(cmd: &str) -> Result<Vec<(char, &str)>> {
    let mut out = Vec::new();
    let mut rest = cmd;
    while let Some(c) = rest.chars().next() {
        let tail = &rest[c.len_utf8()..];
        let end = tail.find(|d: char| !(d.is_ascii_digit() || "+-.".contains(d))).unwrap_or(tail.len());
        if !c.is_ascii_uppercase() || end == 0 {
            return Err(format!("不认识的指令 {cmd}"));
        }
        out.push((c, &tail[..end]));
        rest = &tail[end..];
    }
    Ok(out)
}

pub fn draw_gerber(text: &str, win: [f64; 4], px: f64) -> Result<Bitmap> {
    let mut b = Bitmap::new(win, px);
    let mut ap: HashMap<u32, Aperture> = HashMap::new();
    let mut macros: HashMap<String, Vec<String>> = HashMap::new();
    let (mut unit, mut scale) = (None, None);
    let (mut cur, mut pos, mut mode, mut dark) = (None, (0.0, 0.0), 1u32, true);
    let (mut region, mut single) = (None::<Vec<(f64, f64)>>, false);
    let mut ended = false;

    for (k, part) in text.split('%').enumerate() {
        if k % 2 == 1 {
            // 扩展指令，写在一对 % 之间
            let body: Vec<String> = part.split('*').map(|s| s.replace(['\r', '\n'], "").trim().to_string()).filter(|s| !s.is_empty()).collect();
            if let Some(name) = body.first().and_then(|s| s.strip_prefix("AM")) {
                macros.insert(name.to_string(), body[1..].iter().filter(|s| !s.starts_with('0')).cloned().collect());
                continue;
            }
            for c in &body {
                if let Some(f) = c.strip_prefix("FSLA") {
                    let d: Vec<u32> = f.chars().filter_map(|c| c.to_digit(10)).collect();
                    if d.len() != 4 || d[1] != d[3] || !f.starts_with('X') {
                        return Err(format!("不支持的坐标格式 {c}"));
                    }
                    scale = Some(10f64.powi(-(d[1] as i32)));
                } else if c == "MOMM" {
                    unit = Some(1.0);
                } else if c == "MOIN" {
                    unit = Some(25.4);
                } else if let Some(a) = c.strip_prefix("ADD") {
                    let u = unit.ok_or("孔径写在单位前面")?;
                    let e = a.find(|c: char| !c.is_ascii_digit()).ok_or_else(|| format!("孔径定义不完整 {c}"))?;
                    let (name, args) = a[e..].split_once(',').unwrap_or((&a[e..], ""));
                    let v = args.split('X').filter(|s| !s.is_empty()).map(|s| s.trim().parse().map_err(|_| format!("孔径参数不对 {c}"))).collect::<Result<Vec<f64>>>()?;
                    let one = match macros.get(name) {
                        Some(m) => from_macro(m, &v, u)?,
                        None => standard(name, &v, u)?,
                    };
                    ap.insert(a[..e].parse().map_err(|_| format!("孔径编号不对 {c}"))?, one);
                } else if c == "LPD" || c == "LPC" {
                    dark = c == "LPD";
                } else if !(["TF", "TA", "TO", "TD", "LN", "IN"].iter().any(|p| c.starts_with(p)) || ["IPPOS", "SR", "SRX1Y1I0J0", "SRX1Y1I0.0J0.0", "LMN", "LR0", "LR0.0", "LS1", "LS1.0"].contains(&c.as_str())) {
                    return Err(format!("不支持的指令 {c}"));
                }
            }
            continue;
        }
        for cmd in part.split('*').map(str::trim).filter(|s| !s.is_empty() && !s.starts_with("G04") && !s.starts_with("G4 ")) {
            if ended {
                break;
            }
            let (mut x, mut y, mut i, mut j, mut op) = (None, None, 0.0, 0.0, None);
            for (c, v) in words(cmd)? {
                let coord = || -> Result<f64> {
                    let s: f64 = scale.ok_or("坐标写在格式前面")?;
                    let u: f64 = unit.ok_or("坐标写在单位前面")?;
                    Ok(v.parse::<i64>().map_err(|_| format!("坐标不对 {cmd}"))? as f64 * s * u)
                };
                let code = || v.parse::<u32>().map_err(|_| format!("不认识的指令 {cmd}"));
                match c {
                    'X' => x = Some(coord()?),
                    'Y' => y = Some(coord()?),
                    'I' => i = coord()?,
                    'J' => j = coord()?,
                    'D' => match code()? {
                        d @ 1..=3 => op = Some(d),
                        d if d >= 10 => cur = Some(d),
                        _ => return Err(format!("不认识的指令 {cmd}")),
                    },
                    'G' => match code()? {
                        g @ 1..=3 => mode = g,
                        36 => region = Some(Vec::new()),
                        37 => b.polygon(&region.take().ok_or("G37 前面没有 G36")?, dark),
                        74 => single = true,
                        75 => single = false,
                        54 | 55 | 90 => {}
                        70 => unit = Some(25.4),
                        71 => unit = Some(1.0),
                        _ => return Err(format!("不支持的指令 {cmd}")),
                    },
                    'M' => ended = matches!(code()?, 0 | 2),
                    _ => return Err(format!("不认识的指令 {cmd}")),
                }
            }
            if op.is_none() && x.is_none() && y.is_none() {
                continue;
            }
            let to = (x.unwrap_or(pos.0), y.unwrap_or(pos.1));
            match op.unwrap_or(1) {
                2 => {
                    if let Some(p) = region.as_mut() {
                        b.polygon(p, dark);
                        p.clear();
                    }
                }
                1 => {
                    let mut path = vec![to];
                    if mode != 1 {
                        if single {
                            return Err("不支持单象限圆弧（G74）".into());
                        }
                        path = arc(pos, to, (pos.0 + i, pos.1 + j), mode == 2, px);
                    }
                    if let Some(p) = region.as_mut() {
                        if p.is_empty() {
                            p.push(pos);
                        }
                        p.extend(path);
                    } else {
                        let a = cur.and_then(|c| ap.get(&c)).ok_or_else(|| format!("画线时没有选孔径：{cmd}"))?;
                        let w = a.round.ok_or("只支持用圆形孔径画线")?;
                        let mut from = pos;
                        for q in path {
                            b.stroke(from, q, w, true, dark);
                            from = q;
                        }
                    }
                }
                _ => cur.and_then(|c| ap.get(&c)).ok_or_else(|| format!("放焊盘时没有选孔径：{cmd}"))?.flash(&mut b, to.0, to.1, dark),
            }
            pos = to;
        }
    }
    if !ended {
        return Err("文件没有结束标记 M02，可能不完整".into());
    }
    Ok(b)
}

/// 圆弧拆成折线，不含起点；起点和终点重合时是整圆
fn arc(a: (f64, f64), b: (f64, f64), c: (f64, f64), clockwise: bool, px: f64) -> Vec<(f64, f64)> {
    let r = (a.0 - c.0).hypot(a.1 - c.1);
    let t0 = (a.1 - c.1).atan2(a.0 - c.0);
    let mut d = (b.1 - c.1).atan2(b.0 - c.0) - t0;
    if clockwise {
        while d >= -1e-9 { d -= TAU }
    } else {
        while d <= 1e-9 { d += TAU }
    }
    let n = ((d.abs() * r / (2.0 * px)) as usize).max(4);
    (1..n).map(|k| t0 + d * k as f64 / n as f64).map(|t| (c.0 + r * t.cos(), c.1 + r * t.sin())).chain([b]).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hole {
    pub d: f64,
    pub x: f64,
    pub y: f64,
    /// 槽孔的另一头；圆孔没有
    pub to: Option<(f64, f64)>,
}

impl Hole {
    pub fn draw(&self, b: &mut Bitmap) {
        match self.to {
            Some(q) => b.stroke((self.x, self.y), q, self.d, true, true),
            None => b.disc(self.x, self.y, self.d / 2.0, true),
        }
    }
}

/// 只支持带小数点的坐标
pub fn read_drill(text: &str) -> Result<Vec<Hole>> {
    let (mut unit, mut tool, mut out) = (1.0, None, Vec::new());
    let mut dia: HashMap<u32, f64> = HashMap::new();
    for line in text.lines().map(|l| l.split(';').next().unwrap_or("").trim()) {
        if line.starts_with("METRIC") || line == "M71" {
            unit = 1.0;
        } else if line.starts_with("INCH") || line == "M72" {
            unit = 25.4;
        } else if let Some(t) = line.strip_prefix('T') {
            let e = t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len());
            let n = t[..e].parse().map_err(|_| format!("刀具编号不对 {line}"))?;
            if let Some(p) = t.find('C') {
                let s = &t[p + 1..];
                let e = s.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(s.len());
                dia.insert(n, s[..e].parse::<f64>().map_err(|_| format!("孔径不对 {line}"))? * unit);
            }
            tool = Some(n);
        } else if line.starts_with("G00") || line.starts_with("M15") {
            return Err(format!("还不支持铣槽 {line}"));
        } else if line.starts_with('X') {
            let point = |s: &str| -> Result<(f64, f64)> {
                let (x, y) = s.strip_prefix('X').and_then(|s| s.split_once('Y')).ok_or_else(|| format!("钻孔坐标不完整 {line}"))?;
                if !(x.contains('.') || y.contains('.')) {
                    return Err("钻孔坐标没有小数点，格式不明".into());
                }
                let num = |s: &str| s.parse::<f64>().map(|v| v * unit).map_err(|_| format!("钻孔坐标不对 {line}"));
                Ok((num(x)?, num(y)?))
            };
            let (p, to) = match line.split_once("G85") {
                Some((a, b)) => (point(a)?, Some(point(b)?)),
                None => (point(line)?, None),
            };
            let d = *tool.and_then(|t| dia.get(&t)).ok_or_else(|| format!("钻孔前没有选刀具：{line}"))?;
            out.push(Hole { d, x: p.0, y: p.1, to });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// 画出来的面积，平方毫米；窗口 10 × 10，每像素 0.01
    fn area(body: &str) -> Result<f64> {
        let t = format!("%FSLAX46Y46*%%MOMM*%{body}M02*");
        let b = draw_gerber(&t, [0.0, 0.0, 10.0, 10.0], 0.01)?;
        Ok(b.data.iter().filter(|v| **v).count() as f64 * 1e-4)
    }
    fn near(body: &str, want: f64) {
        let a = area(body).unwrap();
        assert!((a / want - 1.0).abs() < 0.01, "面积 {a}，应为 {want}：{body}");
    }

    #[test]
    fn standard_apertures() {
        near("%ADD10C,2*%D10*X5000000Y5000000D03*", PI);
        near("%ADD10R,2X1*%D10*X5000000Y5000000D03*", 2.0);
        near("%ADD10O,3X1*%D10*X5000000Y5000000D03*", 2.0 + PI / 4.0);
        near("%ADD10O,1X3*%D10*X5000000Y5000000D03*", 2.0 + PI / 4.0);
        near("%ADD10O,2X2*%D10*X5000000Y5000000D03*", PI);
        near("%ADD10P,2X6*%D10*X5000000Y5000000D03*", 6.0 * 3f64.sqrt() / 4.0);
    }

    #[test]
    fn tracks_arcs_and_regions() {
        near("%ADD10C,0.5*%D10*X2000000Y5000000D02*G01X8000000D01*", 3.0 + PI / 16.0);
        near("%ADD10C,0.4*%D10*G75*X7000000Y5000000D02*G03X7000000Y5000000I-2000000J0D01*", 2.0 * PI * 2.0 * 0.4);
        near("%ADD10C,0.4*%D10*G75*X7000000Y5000000D02*G02X5000000Y3000000I-2000000J0D01*", PI * 0.4 + PI * 0.04);
        near("G36*X1000000Y1000000D02*G01X5000000D01*Y4000000D01*X1000000D01*Y1000000D01*G37*", 12.0);
        near("G36*X1000000Y1000000D02*G01X5000000D01*Y5000000D01*X1000000D01*Y1000000D01*G37*%LPC*%%ADD10R,2X2*%D10*X3000000Y3000000D03*", 12.0);
    }

    #[test]
    fn macros_with_arithmetic_and_holes() {
        near("%AMBOX*21,1,$1,$2x0.5,0,0,30*%%ADD10BOX,3X2*%D10*X5000000Y5000000D03*", 3.0);
        near("%AMV*$3=$1-$2*21,1,$3,$3,0,0,0*%%ADD10V,3X1*%D10*X5000000Y5000000D03*", 4.0);
        // 圆环套在一整块铜上：挖空只作用于宏自己，下面的铜还在
        near("%AMRING*1,1,4,0,0*1,0,2,0,0*%%ADD10RING*%D10*X5000000Y5000000D03*", 3.0 * PI);
        near("%AMRING*1,1,4,0,0*1,0,2,0,0*%%ADD10RING*%%ADD11R,8X8*%D11*X5000000Y5000000D03*D10*X5000000Y5000000D03*", 64.0);
    }

    #[test]
    fn unknown_things_are_errors() {
        for t in ["%SRX2Y1I5J0*%", "%ADD10C,1X0.5*%", "%AMT*7,0,0,1,0.5,0.1,0*%%ADD10T*%", "D99*X1Y1D03*", "G07*", "%ADD10R,1X1*%D10*X0Y0D02*X1000000D01*"] {
            assert!(area(t).is_err(), "应该报错：{t}");
        }
        assert!(draw_gerber("%FSLAX46Y46*%%MOMM*%", [0.0, 0.0, 1.0, 1.0], 0.1).is_err());
    }

    #[test]
    fn drill() {
        let h = read_drill("M48\nMETRIC\nT1C0.200\nT02F00S00C0.3\n%\nT1\nX1.5Y-2.25\nT02\nX3.0Y4.0\nM30").unwrap();
        assert_eq!(h, [Hole { d: 0.2, x: 1.5, y: -2.25, to: None }, Hole { d: 0.3, x: 3.0, y: 4.0, to: None }]);
        assert!(read_drill("M48\nMETRIC\nT1C0.2\nT1\nX100Y200\n").is_err());
        assert!(read_drill("M48\nMETRIC\nT1C0.2\nT1\nG00X1.0Y1.0\nM15\n").is_err());
    }

    #[test]
    fn slot() {
        let h = read_drill("M48\nMETRIC\nT1C0.6\nT1\nX2.0Y5.0G85X4.0Y5.0\n").unwrap();
        assert_eq!(h, [Hole { d: 0.6, x: 2.0, y: 5.0, to: Some((4.0, 5.0)) }]);
        let mut b = Bitmap::new([0.0, 0.0, 10.0, 10.0], 0.01);
        h[0].draw(&mut b);
        let a = b.data.iter().filter(|v| **v).count() as f64 * 1e-4;
        assert!((a / (2.0 * 0.6 + PI * 0.09) - 1.0).abs() < 0.01);
    }
}
