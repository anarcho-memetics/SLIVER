use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IniError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for IniError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "ini error at line {}: {}", self.line, self.message)
        } else {
            write!(f, "ini error: {}", self.message)
        }
    }
}

impl std::error::Error for IniError {}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IniDoc {
    pub sections: BTreeMap<String, BTreeMap<String, String>>,
}

impl IniDoc {
    pub fn parse(input: &str) -> Result<Self, IniError> {
        let mut doc = Self::default();
        let mut current_section = String::new();

        for (idx, raw_line) in input.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = strip_comment(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }

            if let Some(rest) = trimmed.strip_prefix('[') {
                let Some(name) = rest.strip_suffix(']') else {
                    return Err(IniError {
                        line: line_no,
                        message: "missing closing ']' in section header".to_string(),
                    });
                };
                let name = name.trim();
                if name.is_empty() {
                    return Err(IniError {
                        line: line_no,
                        message: "empty section name".to_string(),
                    });
                }
                current_section = name.to_string();
                doc.sections.entry(current_section.clone()).or_default();
                continue;
            }

            let Some((k, v)) = trimmed.split_once('=') else {
                return Err(IniError {
                    line: line_no,
                    message: "expected 'key = value'".to_string(),
                });
            };
            let key = k.trim();
            if key.is_empty() {
                return Err(IniError {
                    line: line_no,
                    message: "empty key before '='".to_string(),
                });
            }

            doc.sections
                .entry(current_section.clone())
                .or_default()
                .insert(key.to_string(), v.trim().to_string());
        }

        Ok(doc)
    }

    pub fn get(&self, section: &str, key: &str) -> Option<&str> {
        self.sections
            .get(section)
            .and_then(|s| s.get(key))
            .map(String::as_str)
    }

    pub fn get_f32(&self, section: &str, key: &str) -> Result<f32, IniError> {
        let raw = self.get(section, key).ok_or_else(|| IniError {
            line: 0,
            message: format!("missing '{key}' in section [{section}]"),
        })?;
        raw.parse::<f32>().map_err(|_| IniError {
            line: 0,
            message: format!("invalid f32 value for '{key}' in [{section}]: '{raw}'"),
        })
    }

    pub fn get_rgb(&self, section: &str, key: &str) -> Result<[f32; 3], IniError> {
        let raw = self.get(section, key).ok_or_else(|| IniError {
            line: 0,
            message: format!("missing '{key}' in section [{section}]"),
        })?;
        let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
        if parts.len() != 3 {
            return Err(IniError {
                line: 0,
                message: format!("expected 3 RGB channels for '{key}' in [{section}]"),
            });
        }
        let mut rgb = [0.0f32; 3];
        for (slot, part) in rgb.iter_mut().zip(parts) {
            *slot = part.parse::<f32>().map_err(|_| IniError {
                line: 0,
                message: format!("invalid RGB channel '{part}' in [{section}].{key}"),
            })?;
        }
        Ok(rgb)
    }
}

fn strip_comment(line: &str) -> &str {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#') || trimmed.starts_with(';') {
        return "";
    }
    // Supports inline comments starting with ';' or '#'
    line.split([';', '#']).next().unwrap_or("")
}

/// Runtime-ready light profile with precomputed Rules 1 and 2 constants.
#[derive(Debug, Clone, PartialEq)]
pub struct LightProfile {
    pub range: f32,
    pub falloff_k: f32,
    pub f_range: f32,
    pub cos_outer: f32,
    pub cos_inner: f32,
    pub cos_search: f32,
    pub color: [f32; 3],
    pub intensity: f32,
}

impl LightProfile {
    pub fn from_section(doc: &IniDoc, section: &str) -> Result<Self, IniError> {
        let range = doc.get_f32(section, "range")?;
        if range <= 0.0 {
            return Err(IniError {
                line: 0,
                message: format!("'range' must be > 0 in [{section}]"),
            });
        }
        let falloff_k = doc.get_f32(section, "falloff_k")?;
        let outer_deg = doc.get_f32(section, "outer_angle_deg")?;
        let inner_deg = doc.get_f32(section, "inner_angle_deg")?;
        let search_deg = doc
            .get_f32(section, "search_angle_deg")
            .unwrap_or((outer_deg + 30.0).min(360.0));
        let color = doc.get_rgb(section, "color")?;
        let intensity = doc.get_f32(section, "intensity")?;

        let f_range = 1.0 / (1.0 + falloff_k * range * range);
        let cos_outer = (outer_deg * 0.5).to_radians().cos();
        let cos_inner = (inner_deg * 0.5).to_radians().cos();
        let cos_search = (search_deg * 0.5).to_radians().cos();

        Ok(Self {
            range,
            falloff_k,
            f_range,
            cos_outer,
            cos_inner,
            cos_search,
            color,
            intensity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_light_profile_ini() {
        let sample = r#"
            # Flashlight profile
            [flashlight]
            range = 10.0           ; maximum reach in meters
            falloff_k = 0.25
            outer_angle_deg = 90.0
            inner_angle_deg = 60.0
            search_angle_deg = 120.0
            color = 1.0, 0.92, 0.80
            intensity = 0.72
        "#;

        let doc = IniDoc::parse(sample).expect("valid ini");
        let prof = LightProfile::from_section(&doc, "flashlight").expect("valid profile");

        assert!((prof.range - 10.0).abs() < 1e-6);
        assert!((prof.f_range - (1.0 / 26.0)).abs() < 1e-6);
        assert!((prof.cos_outer - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((prof.cos_inner - 0.866_025_4).abs() < 1e-5);
        assert!((prof.cos_search - 0.5).abs() < 1e-5);
        assert_eq!(prof.color, [1.0, 0.92, 0.80]);
    }

    #[test]
    fn rejects_malformed_lines() {
        assert!(IniDoc::parse("[unclosed\nk = 1").is_err());
        assert!(IniDoc::parse("[ok]\nmissing_equals").is_err());
        assert!(IniDoc::parse("[ok]\n= value").is_err());
    }
}
