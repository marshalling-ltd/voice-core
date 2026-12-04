//! The colour themes: one palette of named colours that everything an app draws takes its
//! colours from, so switching the theme switches all of them.
//!
//! All themes are dark. Their colours are taken from open-source editor colour schemes, each
//! under the MIT licence:
//! - One Dark, from Atom's One Dark syntax theme (Copyright (c) 2016 GitHub Inc.).
//! - Tokyo Night, from the Tokyo Night VS Code theme (Copyright (c) 2018-present Enkia).
//! - Catppuccin Mocha, from Catppuccin (Copyright (c) 2021 Catppuccin).

use std::sync::atomic::{AtomicU8, Ordering};

use ratatui::style::Color;

/// What each colour means, so nothing drawn picks a colour of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    /// Ordinary text.
    pub text: Color,
    /// Hints, timestamps, borders and anything in the background.
    pub dim: Color,
    /// Focus, headings and the active tab.
    pub accent: Color,
    /// Done, allowed, added lines.
    pub good: Color,
    /// Warnings and work in progress: never red.
    pub warn: Color,
    /// Errors, failures, removed lines.
    pub bad: Color,
    /// Inline code in replies.
    pub code: Color,
    /// The empty part of a gauge.
    pub surface: Color,
    /// Text drawn on an accent background, such as the active tab.
    pub on_accent: Color,
}

/// One of the selectable dark themes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Theme {
    #[default]
    OneDark,
    TokyoNight,
    CatppuccinMocha,
}

impl Theme {
    pub const ALL: [Theme; 3] = [Theme::OneDark, Theme::TokyoNight, Theme::CatppuccinMocha];

    /// The name saved in the config file.
    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Theme::OneDark => "one-dark",
            Theme::TokyoNight => "tokyo-night",
            Theme::CatppuccinMocha => "catppuccin-mocha",
        }
    }

    /// The name shown to the user.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Theme::OneDark => "One Dark",
            Theme::TokyoNight => "Tokyo Night",
            Theme::CatppuccinMocha => "Catppuccin Mocha",
        }
    }

    /// The theme saved as `name`; an unknown or absent name is the default theme.
    #[must_use]
    pub fn from_setting(name: Option<&str>) -> Self {
        let name = name.unwrap_or_default().trim();
        Self::ALL
            .into_iter()
            .find(|t| t.key().eq_ignore_ascii_case(name))
            .unwrap_or_default()
    }

    /// The theme after this one, wrapping round.
    #[must_use]
    pub fn next(self) -> Self {
        let i = Self::ALL.iter().position(|t| *t == self).unwrap_or(0);
        Self::ALL[(i + 1) % Self::ALL.len()]
    }

    #[must_use]
    pub fn palette(self) -> &'static Palette {
        match self {
            Theme::OneDark => &ONE_DARK,
            Theme::TokyoNight => &TOKYO_NIGHT,
            Theme::CatppuccinMocha => &CATPPUCCIN_MOCHA,
        }
    }
}

const fn rgb(hex: u32) -> Color {
    // Truncation is the point: each byte is one channel.
    #[allow(clippy::cast_possible_truncation)]
    Color::Rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

// Colour codes are written as the schemes publish them.
#[allow(clippy::unreadable_literal)]
const ONE_DARK: Palette = Palette {
    text: rgb(0xABB2BF),
    dim: rgb(0x7F848E),
    accent: rgb(0x56B6C2),
    good: rgb(0x98C379),
    warn: rgb(0xE5C07B),
    bad: rgb(0xE06C75),
    code: rgb(0xD19A66),
    surface: rgb(0x3E4451),
    on_accent: rgb(0x282C34),
};

// Colour codes are written as the schemes publish them.
#[allow(clippy::unreadable_literal)]
const TOKYO_NIGHT: Palette = Palette {
    text: rgb(0xC0CAF5),
    dim: rgb(0x737AA2),
    accent: rgb(0x7DCFFF),
    good: rgb(0x9ECE6A),
    warn: rgb(0xE0AF68),
    bad: rgb(0xF7768E),
    code: rgb(0xFF9E64),
    surface: rgb(0x3B4261),
    on_accent: rgb(0x1A1B26),
};

// Colour codes are written as the schemes publish them.
#[allow(clippy::unreadable_literal)]
const CATPPUCCIN_MOCHA: Palette = Palette {
    text: rgb(0xCDD6F4),
    dim: rgb(0x7F849C),
    accent: rgb(0x89DCEB),
    good: rgb(0xA6E3A1),
    warn: rgb(0xF9E2AF),
    bad: rgb(0xF38BA8),
    code: rgb(0xFAB387),
    surface: rgb(0x45475A),
    on_accent: rgb(0x1E1E2E),
};

#[cfg(not(any(test, feature = "test-support")))]
static ACTIVE: AtomicU8 = AtomicU8::new(0);

// Tests run side by side in one process: each keeps its own theme, so switching it in one test
// never changes the colours another one checks.
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static ACTIVE: AtomicU8 = const { AtomicU8::new(0) };
}

fn load() -> u8 {
    #[cfg(not(any(test, feature = "test-support")))]
    return ACTIVE.load(Ordering::Relaxed);
    #[cfg(any(test, feature = "test-support"))]
    return ACTIVE.with(|a| a.load(Ordering::Relaxed));
}

fn store(i: u8) {
    #[cfg(not(any(test, feature = "test-support")))]
    ACTIVE.store(i, Ordering::Relaxed);
    #[cfg(any(test, feature = "test-support"))]
    ACTIVE.with(|a| a.store(i, Ordering::Relaxed));
}

/// The theme everything is drawn in.
#[must_use]
pub fn active() -> Theme {
    Theme::ALL
        .get(usize::from(load()))
        .copied()
        .unwrap_or_default()
}

/// Draw everything in `theme` from the next frame.
pub fn set_active(theme: Theme) {
    let i = Theme::ALL.iter().position(|t| *t == theme).unwrap_or(0);
    // Three themes always fit in a byte.
    #[allow(clippy::cast_possible_truncation)]
    store(i as u8);
}

/// The active theme's colours.
#[must_use]
pub fn palette() -> &'static Palette {
    active().palette()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn channels(c: Color) -> (f64, f64, f64) {
        match c {
            Color::Rgb(r, g, b) => (f64::from(r), f64::from(g), f64::from(b)),
            other => panic!("not an RGB colour: {other:?}"),
        }
    }

    /// Relative luminance, as WCAG defines it.
    fn luminance(c: Color) -> f64 {
        let lin = |v: f64| {
            let v = v / 255.0;
            if v <= 0.039_28 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        let (r, g, b) = channels(c);
        0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    }

    fn contrast(a: Color, b: Color) -> f64 {
        let (hi, lo) = {
            let (x, y) = (luminance(a), luminance(b));
            if x > y { (x, y) } else { (y, x) }
        };
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn every_theme_keeps_its_text_readable_on_its_own_background() {
        for theme in Theme::ALL {
            let p = theme.palette();
            let background = p.on_accent;
            assert!(contrast(p.text, background) >= 4.5, "{theme:?} text");
            // Status colours mark short labels and symbols; 4.0 keeps them clearly readable while
            // leaving the borrowed colours as their authors chose them.
            for (name, colour) in [
                ("accent", p.accent),
                ("good", p.good),
                ("warn", p.warn),
                ("bad", p.bad),
                ("code", p.code),
            ] {
                let ratio = contrast(colour, background);
                assert!(ratio >= 4.0, "{theme:?} {name} contrast {ratio:.2}");
            }
            assert!(contrast(p.dim, background) >= 3.0, "{theme:?} dim");
            assert!(
                contrast(p.on_accent, p.accent) >= 4.5,
                "{theme:?} active tab"
            );
        }
    }

    #[test]
    fn warnings_are_not_red_and_status_colours_are_distinct() {
        for theme in Theme::ALL {
            let p = theme.palette();
            assert_ne!(p.warn, p.bad, "{theme:?}");
            assert_ne!(p.good, p.bad, "{theme:?}");
            let (r, g, _) = channels(p.warn);
            // Orange to yellow: plenty of green next to the red.
            assert!(g / r > 0.6, "{theme:?} warn looks red");
        }
    }

    #[test]
    fn a_saved_name_picks_its_theme_and_anything_else_the_default() {
        for theme in Theme::ALL {
            assert_eq!(Theme::from_setting(Some(theme.key())), theme);
        }
        assert_eq!(Theme::from_setting(Some("Tokyo-Night")), Theme::TokyoNight);
        assert_eq!(Theme::from_setting(Some("solarized")), Theme::OneDark);
        assert_eq!(Theme::from_setting(None), Theme::OneDark);
    }

    #[test]
    fn next_cycles_through_all_three_themes() {
        let mut theme = Theme::OneDark;
        let mut seen = Vec::new();
        for _ in 0..3 {
            seen.push(theme);
            theme = theme.next();
        }
        assert_eq!(theme, Theme::OneDark);
        assert_eq!(seen, Theme::ALL);
    }
}
