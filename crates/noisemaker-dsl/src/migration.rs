//! Forward migration entries (`MIGRATION_ENTRIES`), alias end-of-life date,
//! and draw-key resolution helpers (`draw_key_effect_name`, `draw_key_param_name`).
//!
//! Port of `lang/migration-entries.js`: each renamed or merged effect or
//! renamed input keeps its original name in the migration chain so seeded
//! draws continue to key by the first name in the chain.

/// Date on which deprecated parameter aliases are scheduled for removal.
pub const ALIAS_EOL_DATE: &str = "2028-06-01";

/// Current forward migration revision.
pub const MIGRATION_REVISION: u32 = 5;

/// Kind of entry in [`MIGRATION_ENTRIES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrationKind {
    Rule,
    RenameEffect,
    MergeEffect,
    RenameParam,
}

/// One entry in the forward migration table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MigrationEntry {
    pub revision: u32,
    pub kind: MigrationKind,
    pub name: Option<&'static str>,
    pub op: Option<&'static str>,
    pub from: Option<&'static str>,
    pub to: Option<&'static str>,
}

const fn rule(revision: u32, name: &'static str) -> MigrationEntry {
    MigrationEntry {
        revision,
        kind: MigrationKind::Rule,
        name: Some(name),
        op: None,
        from: None,
        to: None,
    }
}

const fn rename_effect(revision: u32, from: &'static str, to: &'static str) -> MigrationEntry {
    MigrationEntry {
        revision,
        kind: MigrationKind::RenameEffect,
        name: None,
        op: None,
        from: Some(from),
        to: Some(to),
    }
}

const fn rename_param(
    revision: u32,
    op: &'static str,
    from: &'static str,
    to: &'static str,
) -> MigrationEntry {
    MigrationEntry {
        revision,
        kind: MigrationKind::RenameParam,
        name: None,
        op: Some(op),
        from: Some(from),
        to: Some(to),
    }
}

/// All forward migration entries in revision order.
pub const MIGRATION_ENTRIES: &[MigrationEntry] = &[
    rule(1, "camera"),
    rule(2, "moveEffects"),
    rename_effect(2, "classicNoisedeck.cellRefract", "filter.cellRefract"),
    rename_effect(2, "classicNoisedeck.coalesce", "mixer.coalesce"),
    rename_effect(2, "classicNoisedeck.composite", "mixer.composite"),
    rename_effect(2, "classicNoisedeck.kaleido", "filter.kaleido"),
    rename_effect(2, "classicNoisedeck.refract", "filter.refract"),
    rule(3, "discreteInts"),
    rule(4, "inputTextures"),
    rename_param(4, "filter.lighting", "heightMap", "heightTex"),
    rename_param(4, "filter.parallax", "heightMap", "heightTex"),
    rename_param(4, "mixer.alphaMask", "tex", "blendTex"),
    rename_param(4, "mixer.applyMode", "tex", "blendTex"),
    rename_param(4, "mixer.blendMode", "tex", "blendTex"),
    rename_param(4, "mixer.cellSplit", "tex", "blendTex"),
    rename_param(4, "mixer.centerMask", "tex", "blendTex"),
    rename_param(4, "mixer.coalesce", "tex", "blendTex"),
    rename_param(4, "mixer.composite", "tex", "blendTex"),
    rename_param(4, "mixer.distortion", "tex", "displacementTex"),
    rename_param(4, "mixer.focusBlur", "tex", "depthTex"),
    rename_param(4, "mixer.mashup", "source", "baseTex"),
    rename_param(4, "mixer.mashup", "layer0_tex", "layer0Tex"),
    rename_param(4, "mixer.mashup", "layer1_tex", "layer1Tex"),
    rename_param(4, "mixer.mashup", "layer2_tex", "layer2Tex"),
    rename_param(4, "mixer.mashup", "layer3_tex", "layer3Tex"),
    rename_param(4, "mixer.mashup", "layer4_tex", "layer4Tex"),
    rename_param(4, "mixer.mashup", "layer5_tex", "layer5Tex"),
    rename_param(4, "mixer.mashup", "layer6_tex", "layer6Tex"),
    rename_param(4, "mixer.mashup", "layer7_tex", "layer7Tex"),
    rename_param(4, "mixer.patternMix", "tex", "blendTex"),
    rename_param(4, "mixer.shadow", "tex", "blendTex"),
    rename_param(4, "mixer.shapeMask", "tex", "blendTex"),
    rename_param(4, "mixer.split", "tex", "blendTex"),
    rename_param(4, "mixer.thresholdMix", "tex", "blendTex"),
    rename_param(4, "mixer.uvRemap", "tex", "uvTex"),
    rename_param(4, "render.pointsBillboardRender", "tex", "spriteTex"),
    rename_param(4, "synth.cellularAutomata", "tex", "seedTex"),
    rename_param(4, "synth.mnca", "tex", "seedTex"),
    rename_param(4, "synth.navierStokes", "tex", "forceTex"),
    rename_param(4, "synth.reactionDiffusion", "tex", "seedTex"),
    rename_param(4, "synth.remap", "zone0_tex", "zone0Tex"),
    rename_param(4, "synth.remap", "zone1_tex", "zone1Tex"),
    rename_param(4, "synth.remap", "zone2_tex", "zone2Tex"),
    rename_param(4, "synth.remap", "zone3_tex", "zone3Tex"),
    rename_param(4, "synth.remap", "zone4_tex", "zone4Tex"),
    rename_param(4, "synth.remap", "zone5_tex", "zone5Tex"),
    rename_param(4, "synth.remap", "zone6_tex", "zone6Tex"),
    rename_param(4, "synth.remap", "zone7_tex", "zone7Tex"),
    rename_param(4, "synth.subdivide", "tex", "colorTex"),
    rename_param(4, "synth3d.cellularAutomata3d", "source", "seedVol"),
    rename_param(4, "synth3d.cellularAutomata3d", "geoSource", "seedGeo"),
    rename_param(4, "synth3d.heightmap3d", "tex", "colorTex"),
    rename_param(4, "synth3d.reactionDiffusion3d", "source", "seedVol"),
    rename_param(4, "synth3d.reactionDiffusion3d", "geoSource", "seedGeo"),
    rule(5, "meshAndLitCamera"),
];

/// Highest revision among `entries`, or `0` when empty.
pub fn revision_of(entries: &[MigrationEntry]) -> u32 {
    entries.iter().map(|e| e.revision).max().unwrap_or(0)
}

fn renames_effect(entry: &MigrationEntry) -> bool {
    matches!(
        entry.kind,
        MigrationKind::RenameEffect | MigrationKind::MergeEffect
    )
}

fn only<'a>(
    entries: &'a [MigrationEntry],
    pred: impl Fn(&MigrationEntry) -> bool,
) -> Option<&'a MigrationEntry> {
    let mut found = None;
    for entry in entries {
        if pred(entry) {
            if found.is_some() {
                return None;
            }
            found = Some(entry);
        }
    }
    found
}

fn op_chain(op: &str, entries: &[MigrationEntry]) -> Vec<String> {
    let mut chain = vec![op.to_owned()];
    loop {
        let name = chain.last().expect("non-empty").clone();
        let Some(entry) = only(entries, |e| {
            renames_effect(e) && e.to == Some(name.as_str())
        }) else {
            return chain;
        };
        let Some(from) = entry.from else {
            return chain;
        };
        if chain.iter().any(|existing| existing == from) {
            return chain;
        }
        chain.push(from.to_owned());
    }
}

/// First name of an op through rename and merge entries: the name its elements
/// draw under.
pub fn draw_key_effect_name(op: &str) -> String {
    draw_key_effect_name_with(op, MIGRATION_ENTRIES)
}

/// [`draw_key_effect_name`] with a custom entry slice.
pub fn draw_key_effect_name_with(op: &str, entries: &[MigrationEntry]) -> String {
    op_chain(op, entries).pop().unwrap_or_else(|| op.to_owned())
}

/// First name of an input through the rename entries of its op's chain: the
/// name its draws are keyed by.
pub fn draw_key_param_name(op: &str, param: &str) -> String {
    draw_key_param_name_with(op, param, MIGRATION_ENTRIES)
}

/// [`draw_key_param_name`] with a custom entry slice.
pub fn draw_key_param_name_with(op: &str, param: &str, entries: &[MigrationEntry]) -> String {
    let ops = op_chain(op, entries);
    let mut name = param.to_owned();
    let mut seen = vec![name.clone()];
    loop {
        let Some(entry) = only(entries, |e| {
            e.kind == MigrationKind::RenameParam
                && e.op.is_some_and(|eop| ops.iter().any(|o| o == eop))
                && e.to == Some(name.as_str())
        }) else {
            return name;
        };
        let Some(from) = entry.from else {
            return name;
        };
        if seen.iter().any(|existing| existing == from) {
            return name;
        }
        name = from.to_owned();
        seen.push(name.clone());
    }
}

/// If `old_op` was moved/renamed by a `RenameEffect` entry, returns its target op.
pub fn moved_effect_target(old_op: &str) -> Option<&'static str> {
    MIGRATION_ENTRIES.iter().find_map(|e| {
        if e.kind == MigrationKind::RenameEffect && e.from == Some(old_op) {
            e.to
        } else {
            None
        }
    })
}

/// Returns `(old_name, new_name)` renamed input pairs declared for `op` (or any
/// op in `op`'s rename chain).
pub fn renamed_input_aliases_for(op: &str) -> Vec<(&'static str, &'static str)> {
    let ops = op_chain(op, MIGRATION_ENTRIES);
    MIGRATION_ENTRIES
        .iter()
        .filter_map(|e| {
            if e.kind == MigrationKind::RenameParam
                && e.op.is_some_and(|eop| ops.iter().any(|o| o == eop))
            {
                Some((e.from?, e.to?))
            } else {
                None
            }
        })
        .collect()
}
