################################################################################
# Base generator architecture: simple MLP
################################################################################

nn_model <- function(in_dim, noise_dim, hidden_dim = 100, out_dim, num_layer = 3) {
  if (!requireNamespace("torch", quietly = TRUE)) {
    stop(
      "This function requires the 'torch' package. Install it with install.packages('torch').",
      call. = FALSE
    )
  }
  
  if (num_layer <= 2) {
    gen_model <- torch::nn_sequential(
      torch::nn_linear(in_dim + noise_dim, hidden_dim),
      torch::nn_elu(),
      torch::nn_batch_norm1d(hidden_dim),
      torch::nn_linear(hidden_dim, out_dim)
    )
  } else {
    hid <- torch::nn_sequential(
      torch::nn_linear(hidden_dim, hidden_dim),
      torch::nn_elu(),
      torch::nn_batch_norm1d(hidden_dim)
    )
    
    if (num_layer > 3) {
      for (lay in 3:num_layer) {
        hid <- torch::nn_sequential(
          hid,
          torch::nn_sequential(
            torch::nn_linear(hidden_dim, hidden_dim),
            torch::nn_elu(),
            torch::nn_batch_norm1d(hidden_dim)
          )
        )
      }
    }
    
    gen_model <- torch::nn_sequential(
      torch::nn_sequential(
        torch::nn_linear(in_dim + noise_dim, hidden_dim),
        torch::nn_elu(),
        torch::nn_batch_norm1d(hidden_dim)
      ),
      hid,
      torch::nn_linear(hidden_dim, out_dim)
    )
  }
  
  gen_model
}


################################################################################
# Encoder helpers
################################################################################

resolve_encoder_type <- function(input_dim,
                                 encoder_type = c("none", "linear", "mlp", "lookup"),
                                 input_name = "input",
                                 warn_dim_threshold = 3,
                                 warn_high_dim = TRUE) {
  encoder_type <- match.arg(encoder_type)
  
  if (
    warn_high_dim &&
    encoder_type == "none" &&
    input_dim > warn_dim_threshold
  ) {
    warning(
      input_name,
      " has dimension ",
      input_dim,
      " > ",
      warn_dim_threshold,
      ", but encoder_type = 'none'. ",
      "Consider encoder_type = 'lookup' for one-hot/categorical inputs, ",
      "'linear' for continuous linear compression, 
      or 'mlp' for nonlinear continuous encoding.",
      call. = FALSE
    )
  }
  
  encoder_type
}


encoder_out_dim <- function(input_dim,
                            emb_dim,
                            encoder_type) {
  if (encoder_type == "none") {
    input_dim
  } else {
    emb_dim
  }
}


make_encoder <- function(input_dim,
                         emb_dim,
                         encoder_type = c("none", "linear", "mlp", "lookup"),
                         warn_dim_threshold = 3,
                         use_bn = TRUE,
                         input_name = "input",
                         warn_high_dim = TRUE) {
  
  encoder_type <- resolve_encoder_type(
    input_dim = input_dim,
    encoder_type = encoder_type,
    warn_dim_threshold = warn_dim_threshold,
    input_name = input_name,
    warn_high_dim = warn_high_dim
  )
  
  if (encoder_type == "none") {
    return(NULL)
  }
  
  if (encoder_type == "linear") {
    return(
      torch::nn_linear(
        in_features = input_dim,
        out_features = emb_dim,
        bias = TRUE
      )
    )
  }
  
  # For one-hot encoded categorical inputs.
  # This is equivalent to an embedding lookup via Z %*% embedding_matrix.
  if (encoder_type == "lookup") {
    return(
      torch::nn_linear(
        in_features = input_dim,
        out_features = emb_dim,
        bias = FALSE
      )
    )
  }
  
  if (encoder_type == "mlp") {
    if (use_bn) {
      return(
        torch::nn_sequential(
          torch::nn_linear(input_dim, emb_dim),
          torch::nn_elu(),
          torch::nn_batch_norm1d(emb_dim)
        )
      )
    } else {
      return(
        torch::nn_sequential(
          torch::nn_linear(input_dim, emb_dim),
          torch::nn_elu()
        )
      )
    }
  }
  
  stop("Unknown encoder_type: ", encoder_type)
}


apply_encoder <- function(x, encoder, encoder_type) {
  if (encoder_type == "none") {
    x
  } else {
    encoder(x)
  }
}


################################################################################
# DIV g model: g(Z, eps_X, eps_H, W) -> X
################################################################################

model_div_g <- torch::nn_module(
  "model_div_g",
  
  initialize = function(z_dim,
                        epsx_dim,
                        epsh_dim,
                        z_emb_dim = 32,
                        z_encoder_type = c("none", "linear", "mlp", "lookup"),
                        w_dim = 0,
                        warn_dim_threshold = 3,
                        hidden_dim = 100,
                        out_dim,
                        num_layer = 3,
                        use_bn_z = TRUE,
                        ...) {
    
    self$z_dim <- as.integer(z_dim)
    self$z_emb_dim <- as.integer(z_emb_dim)
    self$w_dim <- as.integer(w_dim)
    self$out_dim <- as.integer(out_dim)
    
    self$epsx_dim <- as.integer(epsx_dim)
    self$epsh_dim <- as.integer(epsh_dim)
    self$noise_dim <- as.integer(epsx_dim + epsh_dim)
    
    self$use_w <- w_dim > 0
    
    self$z_encoder_type <- resolve_encoder_type(
      input_dim = z_dim,
      encoder_type = z_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      input_name = "Z in model_div_g",
      warn_high_dim = TRUE
    )
    
    self$z_encoder <- make_encoder(
      input_dim = z_dim,
      emb_dim = z_emb_dim,
      encoder_type = self$z_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      use_bn = use_bn_z,
      input_name = "Z in model_div_g",
      warn_high_dim = FALSE
    )
    
    z_in_dim <- encoder_out_dim(
      input_dim = z_dim,
      emb_dim = z_emb_dim,
      encoder_type = self$z_encoder_type
    )
    
    self$g_net <- nn_model(
      in_dim = z_in_dim + w_dim,
      noise_dim = epsx_dim + epsh_dim,
      hidden_dim = hidden_dim,
      out_dim = out_dim,
      num_layer = num_layer
    )
  },
  
  forward = function(Z, eps_x, eps_h, W = NULL) {
    Z <- Z$to(dtype = torch::torch_float())
    eps_x <- eps_x$to(dtype = torch::torch_float())
    eps_h <- eps_h$to(dtype = torch::torch_float())
    
    z_rep <- apply_encoder(
      x = Z,
      encoder = self$z_encoder,
      encoder_type = self$z_encoder_type
    )
    
    if (self$use_w) {
      if (is.null(W)) {
        stop("W was used when initializing model_div_g, but W is NULL in forward().")
      }
      
      W <- W$to(dtype = torch::torch_float())
      cond <- torch::torch_cat(list(z_rep, W), dim = 2)
    } else {
      cond <- z_rep
    }
    
    input_g <- torch::torch_cat(
      list(cond, eps_x, eps_h),
      dim = 2
    )
    
    self$g_net(input_g)
  }
)


################################################################################
# DIV f model: f(X, eps_Y, eps_H, W) -> Y
################################################################################

model_div_f <- torch::nn_module(
  "model_div_f",
  
  initialize = function(x_dim,
                        epsy_dim,
                        epsh_dim,
                        x_emb_dim = 128,
                        x_encoder_type = c("none", "linear", "mlp", "lookup"),
                        w_dim = 0,
                        warn_dim_threshold = 3,
                        hidden_dim = 100,
                        out_dim,
                        num_layer = 3,
                        use_bn_x = TRUE,
                        ...) {
    
    self$x_dim <- as.integer(x_dim)
    self$x_emb_dim <- as.integer(x_emb_dim)
    self$w_dim <- as.integer(w_dim)
    self$out_dim <- as.integer(out_dim)
    
    self$epsy_dim <- as.integer(epsy_dim)
    self$epsh_dim <- as.integer(epsh_dim)
    self$noise_dim <- as.integer(epsy_dim + epsh_dim)
    
    self$use_w <- w_dim > 0
    
    self$x_encoder_type <- resolve_encoder_type(
      input_dim = x_dim,
      encoder_type = x_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      input_name = "X in model_div_f",
      warn_high_dim = TRUE
    )
    
    self$x_encoder <- make_encoder(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      use_bn = use_bn_x,
      input_name = "X in model_div_f",
      warn_high_dim = FALSE
    )
    
    x_in_dim <- encoder_out_dim(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type
    )
    
    self$f_net <- nn_model(
      in_dim = x_in_dim + w_dim,
      noise_dim = epsy_dim + epsh_dim,
      hidden_dim = hidden_dim,
      out_dim = out_dim,
      num_layer = num_layer
    )
  },
  
  forward = function(X_raw, eps_y, eps_h, W = NULL) {
    X_raw <- X_raw$to(dtype = torch::torch_float())
    eps_y <- eps_y$to(dtype = torch::torch_float())
    eps_h <- eps_h$to(dtype = torch::torch_float())
    
    x_rep <- apply_encoder(
      x = X_raw,
      encoder = self$x_encoder,
      encoder_type = self$x_encoder_type
    )
    
    if (self$use_w) {
      if (is.null(W)) {
        stop("W was used when initializing model_div_f, but W is NULL in forward().")
      }
      
      W <- W$to(dtype = torch::torch_float())
      cond <- torch::torch_cat(list(x_rep, W), dim = 2)
    } else {
      cond <- x_rep
    }
    
    input_f <- torch::torch_cat(
      list(cond, eps_y, eps_h),
      dim = 2
    )
    
    self$f_net(input_f)
  }
)