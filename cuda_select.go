package goformer

import "fmt"

// uploadModelToCUDA converts a CPU model (weights validated and loaded from
// safetensors) into its CUDA counterpart on the given device.
func uploadModelToCUDA(mdl causalModel, cfg *modelConfig, deviceID int) (causalModel, error) {
	ctx, err := newCUDAContext(deviceID)
	if err != nil {
		return nil, err
	}
	var out causalModel
	switch m := mdl.(type) {
	case *denseModel:
		out, err = newCUDADenseModel(m, ctx)
	case *gemmaModel:
		out, err = newCUDAGemmaModel(m, ctx)
	default:
		err = fmt.Errorf("architecture %q does not support the CUDA backend", cfg.ModelType)
	}
	if err != nil {
		_ = ctx.close()
		return nil, err
	}
	return out, nil
}
