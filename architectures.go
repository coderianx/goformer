package goformer

import (
	"sort"
	"strings"
)

// architectureBuilder constructs a causal model for a normalized model family
// from its parsed configuration and weight store.
type architectureBuilder func(cfg *modelConfig, ws *weightStore) (causalModel, error)

// modelBuilders maps a normalized model family (cfg.ModelType) to its builder.
// Architecture files register themselves in init functions, so adding a new
// model family only requires a new file plus a registration call.
var modelBuilders = map[string]architectureBuilder{}

// registerArchitecture registers a builder for a normalized model family.
func registerArchitecture(family string, builder architectureBuilder) {
	if family == "" || builder == nil {
		panic("goformer: registerArchitecture requires a family name and a builder")
	}
	if _, exists := modelBuilders[family]; exists {
		panic("goformer: duplicate architecture registration for " + family)
	}
	modelBuilders[family] = builder
}

// architectureBuilderFor returns the registered builder for a model family.
func architectureBuilderFor(family string) (architectureBuilder, bool) {
	b, ok := modelBuilders[family]
	return b, ok
}

// supportedModelTypes returns the registered model families in stable order.
func supportedModelTypes() []string {
	families := make([]string, 0, len(modelBuilders))
	for fam := range modelBuilders {
		families = append(families, fam)
	}
	sort.Strings(families)
	return families
}

func supportedModelTypesString() string {
	return strings.Join(supportedModelTypes(), ", ")
}
