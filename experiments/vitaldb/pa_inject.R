################################################################################
# Inject the post-additive outcome generator into an already loaded invDIV
# package (after devtools::load_all() of the invDIV repo):
#     f(x, v, e) = f1(x) + f2(v, e)
# The constructor has the same signature as the repo's model_f, and f1, f2 use
# the same nn_model blocks (width, depth, batch norm) as the original network.
# Nothing in the repo is modified; only the binding `model_f` in the loaded
# namespace is replaced, so train_gen_hf() builds the post-additive generator.
################################################################################

local({
  ns <- asNamespace("invDIV")

  model_f_pa <- torch::nn_module(
    "model_f_pa",
    initialize = function(x_dim, h_dim, epsy_dim, x_emb_dim = 128,
                          x_encoder_type = "none", warn_dim_threshold = 3,
                          hidden_dim = 100, out_dim, num_layer = 3, use_bn_x = TRUE) {
      self$x_dim <- as.integer(x_dim); self$h_dim <- as.integer(h_dim)
      self$x_emb_dim <- as.integer(x_emb_dim); self$noise_dim <- as.integer(epsy_dim)
      self$out_dim <- as.integer(out_dim)
      self$x_encoder_type <- ns$resolve_encoder_type(
        input_dim = x_dim, encoder_type = x_encoder_type,
        warn_dim_threshold = warn_dim_threshold, input_name = "X in model_f_pa",
        warn_high_dim = TRUE)
      self$x_encoder <- ns$make_encoder(
        input_dim = x_dim, emb_dim = x_emb_dim, encoder_type = self$x_encoder_type,
        warn_dim_threshold = warn_dim_threshold, use_bn = use_bn_x,
        input_name = "X in model_f_pa", warn_high_dim = FALSE)
      x_in_dim <- ns$encoder_out_dim(x_dim, x_emb_dim, self$x_encoder_type)
      self$f1_net <- ns$nn_model(in_dim = x_in_dim, noise_dim = 0, hidden_dim = hidden_dim,
                                 out_dim = out_dim, num_layer = num_layer)
      self$f2_net <- ns$nn_model(in_dim = h_dim, noise_dim = epsy_dim, hidden_dim = hidden_dim,
                                 out_dim = out_dim, num_layer = num_layer)
    },
    forward = function(X_raw, H_hat, eps_y) {
      X_raw <- X_raw$to(dtype = torch::torch_float())
      H_hat <- H_hat$to(dtype = torch::torch_float())
      eps_y <- eps_y$to(dtype = torch::torch_float())
      x_rep <- ns$apply_encoder(X_raw, self$x_encoder, self$x_encoder_type)
      self$f1_net(x_rep) + self$f2_net(torch::torch_cat(list(H_hat, eps_y), dim = 2))
    }
  )

  if (bindingIsLocked("model_f", ns)) unlockBinding("model_f", ns)
  assign("model_f", model_f_pa, envir = ns)
  cat("[pa_inject] invDIV outcome generator replaced by post-additive model_f_pa\n")
})
