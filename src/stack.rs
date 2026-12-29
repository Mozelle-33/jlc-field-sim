//! 把叠层表变成竖直方向的网格。z 从底面朝上，最上面是第 1 层铜。

const E0: f64 = 8.8541878128e-12;
/// 相邻两格厚度的最大比例
const RATIO: f64 = 1.45;

/// 一层介质
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dielectric {
    /// 厚度，毫米
    pub thickness: f64,
    pub er: f64,
    pub tan: f64,
}

#[derive(Clone, Debug)]
pub struct Options {
    /// 外层铜厚
    pub outer_copper: f64,
    /// 阻焊的厚度和介电常数
    pub mask: (f64, f64),
    /// 最小格子的目标高度
    pub dz: f64,
    /// 板子上下各留多高的空气
    pub air: f64,
    /// 介质损耗在这个频率处等于给定值
    pub f0: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self { outer_copper: 0.035, mask: (0.010, 3.5), dz: 0.03, air: 2.5, f0: 3e9 }
    }
}

/// 铜层在网格里的位置：外层铜占一段（下节点、上节点），内层铜是一张薄片，两个节点相同
#[derive(Clone, Debug, PartialEq)]
pub struct CopperLayer {
    pub name: String,
    pub bottom: usize,
    pub top: usize,
}

#[derive(Clone, Debug)]
pub struct Stack {
    /// 从上到下
    pub copper: Vec<CopperLayer>,
    /// 节点高度，比格子多一个
    pub z: Vec<f64>,
    pub eps: Vec<f64>,
    /// 电导率，S/m
    pub sigma: Vec<f64>,
}

impl Stack {
    /// `copper` 从上到下；`diel` 是相邻铜层之间的介质，比铜层少一个
    pub fn new(copper: &[&str], diel: &[Dielectric], o: &Options) -> Result<Self, String> {
        if copper.len() < 2 || diel.len() != copper.len() - 1 {
            return Err(format!("{} 层铜之间应该有 {} 层介质，给了 {} 层", copper.len(), copper.len().max(1) - 1, diel.len()));
        }
        for (i, n) in copper.iter().enumerate() {
            if copper[..i].contains(n) {
                return Err(format!("铜层名 {n} 重复"));
            }
        }
        if let Some(i) = diel.iter().position(|d| !(d.thickness > 0.0 && d.er >= 1.0 && d.tan >= 0.0)) {
            return Err(format!("{} 和 {} 之间的介质缺少厚度或参数不对：{:?}", copper[i], copper[i + 1], diel[i]));
        }
        if !(o.outer_copper > 0.0 && o.dz > 0.0 && o.air > 0.0 && o.mask.0 >= 0.0 && o.mask.1 >= 1.0) {
            return Err("铜厚、格子高度、空气高度或阻焊参数不对".into());
        }
        // 阻焊比一格薄，按“多出来的介电常数 × 厚度”不变折算到一格里
        let spread = |t: f64| 1.0 + (o.mask.1 - 1.0) * (o.mask.0 / t).min(1.0);
        let mut n = 1;
        while o.dz * (0..n).map(|i| RATIO.powi(i)).sum::<f64>() < o.air {
            n += 1;
        }
        let air = grow(o.dz * 1.2, o.air, n as usize);
        let mut cells: Vec<(f64, f64, f64)> = air.iter().rev().map(|&a| (a, 1.0, 0.0)).collect();
        cells.push((o.dz, spread(o.dz), 0.0));
        let mut at = Vec::with_capacity(copper.len());
        let last = copper.len() - 1;
        at.push((cells.len(), cells.len() + 1));
        cells.push((o.outer_copper, spread(o.outer_copper), 0.0));
        for i in (0..last).rev() {
            let d = diel[i];
            cells.extend(split(d.thickness, o.dz).into_iter().map(|a| (a, d.er, d.tan)));
            at.push((cells.len(), cells.len() + usize::from(i == 0)));
        }
        cells.push((o.outer_copper, spread(o.outer_copper), 0.0));
        cells.push((o.dz, spread(o.dz), 0.0));
        cells.extend(air.iter().map(|&a| (a, 1.0, 0.0)));

        let mut z = vec![0.0];
        for c in &cells {
            z.push(z[z.len() - 1] + c.0);
        }
        Ok(Self {
            copper: copper.iter().zip(at.into_iter().rev()).map(|(n, (bottom, top))| CopperLayer { name: n.to_string(), bottom, top }).collect(),
            z,
            eps: cells.iter().map(|c| c.1).collect(),
            sigma: cells.iter().map(|c| std::f64::consts::TAU * o.f0 * E0 * c.1 * c.2).collect(),
        })
    }

    pub fn layer(&self, name: &str) -> Option<&CopperLayer> {
        self.copper.iter().find(|c| c.name == name)
    }
}

/// n 格从 first 开始均匀变大，总长 total
fn grow(first: f64, total: f64, n: usize) -> Vec<f64> {
    if n == 1 || first * n as f64 >= total {
        return vec![total / n as f64; n];
    }
    let sum = |r: f64| first * (0..n as i32).map(|i| r.powi(i)).sum::<f64>();
    let (mut lo, mut hi) = (1.0, 6.0);
    while sum(hi) < total {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let r = (lo + hi) / 2.0;
        if sum(r) < total { lo = r } else { hi = r }
    }
    (0..n as i32).map(|i| first * lo.powi(i)).collect()
}

/// 厚度 t 的介质：两头密、中间疏
fn split(t: f64, d: f64) -> Vec<f64> {
    if t <= 6.0 * d {
        let n = (t / d).round_ties_even().max(1.0) as usize;
        return vec![t / n as f64; n];
    }
    let mut n = 1;
    while d * (0..n).map(|i| RATIO.powi(i)).sum::<f64>() < t / 2.0 {
        n += 1;
    }
    let half = grow(d, t / 2.0, n as usize);
    half.iter().chain(half.iter().rev()).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(thickness: f64) -> Dielectric {
        Dielectric { thickness, er: 4.2, tan: 0.02 }
    }

    fn check(names: &[&str], t: &[f64]) {
        let s = Stack::new(names, &t.iter().map(|&t| d(t)).collect::<Vec<_>>(), &Options::default()).unwrap();
        assert_eq!(s.z.len(), s.eps.len() + 1);
        assert!(s.z.windows(2).all(|w| w[1] > w[0]));
        for (i, &t) in t.iter().enumerate() {
            let (up, down) = (&s.copper[i], &s.copper[i + 1]);
            assert!((s.z[up.bottom] - s.z[down.top] - t).abs() < 1e-9, "{} 到 {} 的距离不对", up.name, down.name);
            assert!(s.eps[down.top..up.bottom].iter().all(|&e| e == 4.2));
        }
        for (i, c) in s.copper.iter().enumerate() {
            let outer = i == 0 || i == s.copper.len() - 1;
            assert!((s.z[c.top] - s.z[c.bottom] - if outer { 0.035 } else { 0.0 }).abs() < 1e-9);
        }
        let total: f64 = t.iter().sum::<f64>() + 2.0 * (0.035 + 0.03 + 2.5);
        assert!((s.z[s.z.len() - 1] - total).abs() < 1e-6);
    }

    #[test]
    fn two_four_six_eight_layers() {
        check(&["A", "B"], &[1.5]);
        check(&["A", "B", "C", "D"], &[0.12, 1.2, 0.12]);
        check(&["A", "B", "C", "D", "E", "F"], &[0.0994, 0.55, 0.1088, 0.55, 0.0994]);
        check(&["A", "B", "C", "D", "E", "F", "G", "H"], &[0.1, 0.3, 0.1, 0.3, 0.1, 0.3, 0.1]);
    }

    #[test]
    fn missing_thickness_is_an_error() {
        let e = Stack::new(&["顶层", "底层"], &[d(0.0)], &Options::default()).unwrap_err();
        assert!(e.contains("顶层") && e.contains("底层"));
        assert!(Stack::new(&["A", "B", "C"], &[d(0.1)], &Options::default()).is_err());
        assert!(Stack::new(&["A", "A"], &[d(0.1)], &Options::default()).is_err());
    }
}
