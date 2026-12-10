#' #' Define a Generative Neural Network Model
#' #'
#' #' This function defines a generative neural network model for a certain architecture.
#' #' It allows for the tuning of several parameters related to model complexity.
#' #'
#' #' @param input A data frame, matrix, vector,
#' #' or factor variable to be converted to a numeric matrix.
#' #'
#' #' @return A generative neural network model.
#' #'
#' #' @keywords internal
#' 
#' #' Define a Generative Neural Network Model with Intermediate Noise
#' #'
#' #' This function defines a generative neural network model for a certain architecture
#' #' and adds noise to intermediate layers.
#' #'
#' #' @param in_dim Integer. Input dimension.
#' #' @param noise_dim Integer. Dimension of the noise to inject.
#' #' @param hidden_dim Integer. Number of neurons in the hidden layers (default: 100).
#' #' @param out_dim Integer. Output dimension.
#' #' @param num_layer Integer. Number of layers in the model (default: 3).
#' #'
#' #' @return A generative neural network model with intermediate noise injection.
#' #'
#' #' @keywords internal
#' # 


################################################################################
# Base generator architecture
################################################################################

nn_model <- function(in_dim, noise_dim, hidden_dim = 100, out_dim, num_layer = 3) {
  if (num_layer <= 2) {
    gen_model <- nn_sequential(
      nn_linear(in_dim + noise_dim, hidden_dim),
      nn_elu(),
      nn_batch_norm1d(hidden_dim),
      nn_linear(hidden_dim, out_dim)
    )
  } else {
    hid <- nn_sequential(
      nn_linear(hidden_dim, hidden_dim),
      nn_elu(),
      nn_batch_norm1d(hidden_dim)
    )
    
    if (num_layer > 3) {
      for (lay in 3:num_layer) {
        hid <- nn_sequential(
          hid,
          nn_sequential(
            nn_linear(hidden_dim, hidden_dim),
            nn_elu(),
            nn_batch_norm1d(hidden_dim)
          )
        )
      }
    }
    
    gen_model <- nn_sequential(
      nn_sequential(
        nn_linear(in_dim + noise_dim, hidden_dim),
        nn_elu(),
        nn_batch_norm1d(hidden_dim)
      ),
      hid,
      nn_linear(hidden_dim, out_dim)
    )
  }
  
  return(gen_model)
}


################################################################################
# Smart encoder helpers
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
      "'linear' for continuous linear compression, or 'mlp' for nonlinear continuous encoding.",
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
                         encoder_type = c("none", "linear", "mlp"),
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
      nn_linear(
        in_features = input_dim,
        out_features = emb_dim,
        bias = TRUE
      )
    )
  }
  
  if (encoder_type == "lookup") {
    return(
      nn_linear(
        in_features = input_dim,
        out_features = emb_dim,
        bias = FALSE
      )
    )
  }
  
  if (encoder_type == "mlp") {
    if (use_bn) {
      return(
        nn_sequential(
          nn_linear(input_dim, emb_dim),
          nn_elu(),
          nn_batch_norm1d(emb_dim)
        )
      )
    } else {
      return(
        nn_sequential(
          nn_linear(input_dim, emb_dim),
          nn_elu()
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
# Model g: g(Z, eps_X) -> X_hat
################################################################################

model_g <- nn_module(
  "model_g",
  
  initialize = function(z_dim,
                        epsx_dim,
                        z_emb_dim = 32,
                        z_encoder_type = "none",
                        warn_dim_threshold = 3,
                        hidden_dim = 100,
                        out_dim,
                        num_layer = 3) {
    
    self$z_dim <- as.integer(z_dim)
    self$z_emb_dim <- as.integer(z_emb_dim)
    self$noise_dim <- as.integer(epsx_dim)
    self$out_dim <- as.integer(out_dim)
    
    self$z_encoder_type <- resolve_encoder_type(
      input_dim = z_dim,
      encoder_type = z_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      input_name = "Z in model_g",
      warn_high_dim = TRUE
    )
    
    self$z_encoder <- make_encoder(
      input_dim = z_dim,
      emb_dim = z_emb_dim,
      encoder_type = self$z_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      use_bn = TRUE,
      input_name = "Z in model_g",
      warn_high_dim = FALSE
    )
    
    z_in_dim <- encoder_out_dim(
      input_dim = z_dim,
      emb_dim = z_emb_dim,
      encoder_type = self$z_encoder_type
    )
    
    self$g_net <- nn_model(
      in_dim = z_in_dim,
      noise_dim = epsx_dim,
      hidden_dim = hidden_dim,
      out_dim = out_dim,
      num_layer = num_layer
    )
  },
  
  forward = function(Z, eps_x) {
    Z <- Z$to(dtype = torch_float())
    eps_x <- eps_x$to(dtype = torch_float())
    
    z_rep <- apply_encoder(
      x = Z,
      encoder = self$z_encoder,
      encoder_type = self$z_encoder_type
    )
    
    input_g <- torch_cat(
      list(z_rep, eps_x),
      dim = 2
    )
    
    self$g_net(input_g)
  }
)


################################################################################
# Model h: h(X_input, Z, eps_H) -> H_hat
################################################################################

model_h <- nn_module(
  "model_h",
  
  initialize = function(x_dim,
                        z_dim,
                        epsh_dim,
                        x_emb_dim = 128,
                        z_emb_dim = 32,
                        x_encoder_type = "none",
                        z_encoder_type = "none",
                        warn_dim_threshold = 3,
                        hidden_dim = 100,
                        out_dim,
                        num_layer = 3,
                        use_bn_x = TRUE) {
    
    self$x_dim <- as.integer(x_dim)
    self$z_dim <- as.integer(z_dim)
    self$x_emb_dim <- as.integer(x_emb_dim)
    self$z_emb_dim <- as.integer(z_emb_dim)
    self$noise_dim <- as.integer(epsh_dim)
    self$out_dim <- as.integer(out_dim)
    
    self$x_encoder_type <- resolve_encoder_type(
      input_dim = x_dim,
      encoder_type = x_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      input_name = "X in model_h",
      warn_high_dim = TRUE
    )
    
    self$z_encoder_type <- resolve_encoder_type(
      input_dim = z_dim,
      encoder_type = z_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      input_name = "Z in model_h",
      warn_high_dim = TRUE
    )
    
    self$x_encoder <- make_encoder(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      use_bn = use_bn_x,
      input_name = "X in model_h",
      warn_high_dim = FALSE
    )
    
    self$z_encoder <- make_encoder(
      input_dim = z_dim,
      emb_dim = z_emb_dim,
      encoder_type = self$z_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      use_bn = TRUE,
      input_name = "Z in model_h",
      warn_high_dim = FALSE
    )
    
    x_in_dim <- encoder_out_dim(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type
    )
    
    z_in_dim <- encoder_out_dim(
      input_dim = z_dim,
      emb_dim = z_emb_dim,
      encoder_type = self$z_encoder_type
    )
    
    self$h_net <- nn_model(
      in_dim = x_in_dim + z_in_dim,
      noise_dim = epsh_dim,
      hidden_dim = hidden_dim,
      out_dim = out_dim,
      num_layer = num_layer
    )
    
    # Scale s_t of the representation noise eps_H. It is set by
    # train_gen_hf() when the noise is annealed (s_t decreases to 0), so
    # that the fitted h is a deterministic function of (X, Z).
    self$noise_scale <- 1
  },
  
  forward = function(X_input, Z, eps_h) {
    eps_h <- eps_h * self$noise_scale
    X_input <- X_input$to(dtype = torch_float())
    Z <- Z$to(dtype = torch_float())
    eps_h <- eps_h$to(dtype = torch_float())
    
    x_rep <- apply_encoder(
      x = X_input,
      encoder = self$x_encoder,
      encoder_type = self$x_encoder_type
    )
    
    z_rep <- apply_encoder(
      x = Z,
      encoder = self$z_encoder,
      encoder_type = self$z_encoder_type
    )
    
    input_h <- torch_cat(
      list(x_rep, z_rep, eps_h),
      dim = 2
    )
    
    self$h_net(input_h)
  }
)


################################################################################
# Model f: f(X_raw, H_hat, eps_Y) -> Y_hat
################################################################################

model_f <- nn_module(
  "model_f",
  
  initialize = function(x_dim,
                        h_dim,
                        epsy_dim,
                        x_emb_dim = 128,
                        x_encoder_type = "none",
                        warn_dim_threshold = 3,
                        hidden_dim = 100,
                        out_dim,
                        num_layer = 3,
                        use_bn_x = TRUE) {
    
    self$x_dim <- as.integer(x_dim)
    self$h_dim <- as.integer(h_dim)
    self$x_emb_dim <- as.integer(x_emb_dim)
    self$noise_dim <- as.integer(epsy_dim)
    self$out_dim <- as.integer(out_dim)
    
    self$x_encoder_type <- resolve_encoder_type(
      input_dim = x_dim,
      encoder_type = x_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      input_name = "X in model_f",
      warn_high_dim = TRUE
    )
    
    self$x_encoder <- make_encoder(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      use_bn = use_bn_x,
      input_name = "X in model_f",
      warn_high_dim = FALSE
    )
    
    x_in_dim <- encoder_out_dim(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type
    )
    
    self$f_net <- nn_model(
      in_dim = x_in_dim + h_dim,
      noise_dim = epsy_dim,
      hidden_dim = hidden_dim,
      out_dim = out_dim,
      num_layer = num_layer
    )
  },
  
  forward = function(X_raw, H_hat, eps_y) {
    X_raw <- X_raw$to(dtype = torch_float())
    H_hat <- H_hat$to(dtype = torch_float())
    eps_y <- eps_y$to(dtype = torch_float())
    
    x_rep <- apply_encoder(
      x = X_raw,
      encoder = self$x_encoder,
      encoder_type = self$x_encoder_type
    )
    
    input_f <- torch_cat(
      list(x_rep, H_hat, eps_y),
      dim = 2
    )
    
    self$f_net(input_f)
  }
)


################################################################################
# Model f, post-additive form (Assumption M1):
#   f(x, h, eps_Y) = f1(x) + f2(h, eps_Y)
# Same constructor arguments as model_f(); f1 and f2 use the same nn_model
# blocks (width, depth) as the unrestricted generator.
################################################################################

model_f_pa <- nn_module(
  "model_f_pa",
  
  initialize = function(x_dim,
                        h_dim,
                        epsy_dim,
                        x_emb_dim = 128,
                        x_encoder_type = "none",
                        warn_dim_threshold = 3,
                        hidden_dim = 100,
                        out_dim,
                        num_layer = 3,
                        use_bn_x = TRUE) {
    
    self$x_dim <- as.integer(x_dim)
    self$h_dim <- as.integer(h_dim)
    self$x_emb_dim <- as.integer(x_emb_dim)
    self$noise_dim <- as.integer(epsy_dim)
    self$out_dim <- as.integer(out_dim)
    
    self$x_encoder_type <- resolve_encoder_type(
      input_dim = x_dim,
      encoder_type = x_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      input_name = "X in model_f_pa",
      warn_high_dim = TRUE
    )
    
    self$x_encoder <- make_encoder(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type,
      warn_dim_threshold = warn_dim_threshold,
      use_bn = use_bn_x,
      input_name = "X in model_f_pa",
      warn_high_dim = FALSE
    )
    
    x_in_dim <- encoder_out_dim(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type
    )
    
    # f1: deterministic function of x
    self$f1_net <- nn_model(
      in_dim = x_in_dim,
      noise_dim = 0,
      hidden_dim = hidden_dim,
      out_dim = out_dim,
      num_layer = num_layer
    )
    
    # f2: function of the representation h and the outcome noise eps_Y
    self$f2_net <- nn_model(
      in_dim = h_dim,
      noise_dim = epsy_dim,
      hidden_dim = hidden_dim,
      out_dim = out_dim,
      num_layer = num_layer
    )
  },
  
  forward = function(X_raw, H_hat, eps_y) {
    X_raw <- X_raw$to(dtype = torch_float())
    H_hat <- H_hat$to(dtype = torch_float())
    eps_y <- eps_y$to(dtype = torch_float())
    
    x_rep <- apply_encoder(
      x = X_raw,
      encoder = self$x_encoder,
      encoder_type = self$x_encoder_type
    )
    
    self$f1_net(x_rep) + self$f2_net(torch_cat(list(H_hat, eps_y), dim = 2))
  }
)
