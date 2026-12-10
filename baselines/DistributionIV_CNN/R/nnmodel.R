#' Define Neural Network Architectures for joint DIV
#'
#' Main feature-space architecture:
#'
#'   raw PPG X_raw -> external/fold-wise 1D-CNN encoder E -> U
#'
#'   joint DIV receives X = U
#'
#'   g: lookup(Z), eps_X, eps_H, W -> U_hat
#'   f: U, eps_Y, eps_H, W -> Y_hat
#'
#' For this main version use:
#'
#'   z_encoder_type_g = "lookup"
#'   x_encoder_type_f = "none"
#'   g_model_type = "mlp"
#'
#' Optional raw-space ablation:
#'
#'   g_model_type = "cnn1d_decoder"
#'   x_encoder_type_f = "cnn1d"


################################################################################
# Base generator / head architecture
################################################################################

nn_model <- function(in_dim,
                     noise_dim,
                     hidden_dim = 100,
                     out_dim,
                     num_layer = 3) {
  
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
# Optional 1D-CNN encoder for raw PPG
#
# Only used if x_encoder_type_f = "cnn1d".
# In the main feature-space version, X is already U, so use x_encoder_type_f = "none".
################################################################################

make_ppg_cnn_encoder <- function(input_len,
                                 emb_dim = 128,
                                 in_channels = 1,
                                 base_channels = 32,
                                 use_bn = TRUE) {
  
  torch::nn_module(
    "PPGCNNEncoder",
    
    initialize = function() {
      
      self$input_len <- as.integer(input_len)
      self$emb_dim <- as.integer(emb_dim)
      self$in_channels <- as.integer(in_channels)
      self$base_channels <- as.integer(base_channels)
      self$use_bn <- isTRUE(use_bn)
      
      c1 <- self$base_channels
      c2 <- 2 * self$base_channels
      c3 <- 4 * self$base_channels
      
      self$conv1 <- torch::nn_conv1d(
        in_channels = self$in_channels,
        out_channels = c1,
        kernel_size = 15,
        stride = 2,
        padding = 7
      )
      
      self$conv2 <- torch::nn_conv1d(
        in_channels = c1,
        out_channels = c2,
        kernel_size = 9,
        stride = 2,
        padding = 4
      )
      
      self$conv3 <- torch::nn_conv1d(
        in_channels = c2,
        out_channels = c3,
        kernel_size = 7,
        stride = 2,
        padding = 3
      )
      
      self$conv4 <- torch::nn_conv1d(
        in_channels = c3,
        out_channels = c3,
        kernel_size = 5,
        stride = 1,
        padding = 2
      )
      
      if (self$use_bn) {
        self$bn1 <- torch::nn_batch_norm1d(c1)
        self$bn2 <- torch::nn_batch_norm1d(c2)
        self$bn3 <- torch::nn_batch_norm1d(c3)
        self$bn4 <- torch::nn_batch_norm1d(c3)
      }
      
      self$pool <- torch::nn_adaptive_avg_pool1d(output_size = 1)
      
      if (self$use_bn) {
        self$head <- torch::nn_sequential(
          torch::nn_linear(c3, self$emb_dim),
          torch::nn_elu(),
          torch::nn_batch_norm1d(self$emb_dim)
        )
      } else {
        self$head <- torch::nn_sequential(
          torch::nn_linear(c3, self$emb_dim),
          torch::nn_elu()
        )
      }
    },
    
    forward = function(x) {
      # x: [batch, L] -> [batch, 1, L]
      if (x$dim() == 2) {
        x <- x$unsqueeze(2)
      }
      
      x <- self$conv1(x)
      if (self$use_bn) x <- self$bn1(x)
      x <- torch::nnf_elu(x)
      
      x <- self$conv2(x)
      if (self$use_bn) x <- self$bn2(x)
      x <- torch::nnf_elu(x)
      
      x <- self$conv3(x)
      if (self$use_bn) x <- self$bn3(x)
      x <- torch::nnf_elu(x)
      
      x <- self$conv4(x)
      if (self$use_bn) x <- self$bn4(x)
      x <- torch::nnf_elu(x)
      
      x <- self$pool(x)  # [batch, channels, 1]
      x <- x$squeeze(3)  # [batch, channels]
      
      self$head(x)       # [batch, emb_dim]
    }
  )()
}


################################################################################
# Optional 1D-CNN decoder for raw PPG generation
#
# Only used if g_model_type = "cnn1d_decoder".
# In the main feature-space version, use g_model_type = "mlp".
################################################################################

nn_model_ppg_decoder <- function(in_dim,
                                 noise_dim,
                                 hidden_dim = 64,
                                 out_dim,
                                 num_layer = 3) {
  
  torch::nn_module(
    "PPGCNNDecoder",
    
    initialize = function() {
      
      self$in_dim <- as.integer(in_dim)
      self$noise_dim <- as.integer(noise_dim)
      self$hidden_dim <- as.integer(hidden_dim)
      self$out_dim <- as.integer(out_dim)
      self$num_layer <- as.integer(num_layer)
      
      self$input_dim <- self$in_dim + self$noise_dim
      
      # Four stride-2 blocks -> length multiplier 16
      self$latent_len <- as.integer(ceiling(self$out_dim / 16))
      self$start_channels <- as.integer(4 * self$hidden_dim)
      
      self$project <- torch::nn_sequential(
        torch::nn_linear(
          self$input_dim,
          self$start_channels * self$latent_len
        ),
        torch::nn_elu()
      )
      
      self$deconv1 <- torch::nn_sequential(
        torch::nn_conv_transpose1d(
          in_channels = self$start_channels,
          out_channels = 2 * self$hidden_dim,
          kernel_size = 4,
          stride = 2,
          padding = 1
        ),
        torch::nn_batch_norm1d(2 * self$hidden_dim),
        torch::nn_elu()
      )
      
      self$deconv2 <- torch::nn_sequential(
        torch::nn_conv_transpose1d(
          in_channels = 2 * self$hidden_dim,
          out_channels = self$hidden_dim,
          kernel_size = 4,
          stride = 2,
          padding = 1
        ),
        torch::nn_batch_norm1d(self$hidden_dim),
        torch::nn_elu()
      )
      
      self$deconv3 <- torch::nn_sequential(
        torch::nn_conv_transpose1d(
          in_channels = self$hidden_dim,
          out_channels = self$hidden_dim,
          kernel_size = 4,
          stride = 2,
          padding = 1
        ),
        torch::nn_batch_norm1d(self$hidden_dim),
        torch::nn_elu()
      )
      
      self$deconv4 <- torch::nn_sequential(
        torch::nn_conv_transpose1d(
          in_channels = self$hidden_dim,
          out_channels = self$hidden_dim,
          kernel_size = 4,
          stride = 2,
          padding = 1
        ),
        torch::nn_batch_norm1d(self$hidden_dim),
        torch::nn_elu()
      )
      
      self$out_conv <- torch::nn_conv1d(
        in_channels = self$hidden_dim,
        out_channels = 1,
        kernel_size = 7,
        padding = 3
      )
    },
    
    forward = function(input) {
      batch_size <- input$size(1)
      
      h <- self$project(input)
      h <- h$view(c(batch_size, self$start_channels, self$latent_len))
      
      h <- self$deconv1(h)
      h <- self$deconv2(h)
      h <- self$deconv3(h)
      h <- self$deconv4(h)
      
      y <- self$out_conv(h)  # [batch, 1, generated_len]
      
      if (y$size(3) > self$out_dim) {
        y <- y$narrow(3, 1, self$out_dim)
      }
      
      y$view(c(batch_size, self$out_dim))
    }
  )()
}


################################################################################
# Flexible encoder helpers
################################################################################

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
                         encoder_type = c("none", "linear", "mlp", "lookup", "cnn1d"),
                         use_bn = TRUE,
                         input_name = "input") {
  
  encoder_type <- match.arg(encoder_type)
  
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
  
  if (encoder_type == "cnn1d") {
    return(
      make_ppg_cnn_encoder(
        input_len = input_dim,
        emb_dim = emb_dim,
        in_channels = 1,
        base_channels = 32,
        use_bn = use_bn
      )
    )
  }
  
  stop("Unknown encoder_type for ", input_name, ": ", encoder_type)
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
#
# In feature-space:
#   X means U, so out_dim = ppg_emb_dim, e.g. 64.
#
# Main use:
#   z_encoder_type = "lookup"
#   g_model_type = "mlp"
################################################################################

model_div_g <- torch::nn_module(
  "model_div_g",
  
  initialize = function(z_dim,
                        epsx_dim,
                        epsh_dim,
                        z_emb_dim = 32,
                        z_encoder_type = c("lookup", "none", "linear", "mlp"),
                        w_dim = 0,
                        hidden_dim = 100,
                        out_dim,
                        num_layer = 3,
                        g_model_type = c("mlp", "cnn1d_decoder")) {
    
    z_encoder_type <- match.arg(z_encoder_type)
    g_model_type <- match.arg(g_model_type)
    
    self$z_dim <- as.integer(z_dim)
    self$z_emb_dim <- as.integer(z_emb_dim)
    self$z_encoder_type <- z_encoder_type
    
    self$w_dim <- as.integer(w_dim)
    self$out_dim <- as.integer(out_dim)
    
    self$epsx_dim <- as.integer(epsx_dim)
    self$epsh_dim <- as.integer(epsh_dim)
    self$noise_dim <- as.integer(epsx_dim + epsh_dim)
    
    self$use_w <- w_dim > 0
    self$g_model_type <- g_model_type
    
    self$z_encoder <- make_encoder(
      input_dim = z_dim,
      emb_dim = z_emb_dim,
      encoder_type = self$z_encoder_type,
      use_bn = TRUE,
      input_name = "Z in model_div_g"
    )
    
    z_in_dim <- encoder_out_dim(
      input_dim = z_dim,
      emb_dim = z_emb_dim,
      encoder_type = self$z_encoder_type
    )
    
    cond_dim <- z_in_dim + w_dim
    
    if (self$g_model_type == "cnn1d_decoder") {
      self$g_net <- nn_model_ppg_decoder(
        in_dim = cond_dim,
        noise_dim = epsx_dim + epsh_dim,
        hidden_dim = hidden_dim,
        out_dim = out_dim,
        num_layer = num_layer
      )
    } else {
      self$g_net <- nn_model(
        in_dim = cond_dim,
        noise_dim = epsx_dim + epsh_dim,
        hidden_dim = hidden_dim,
        out_dim = out_dim,
        num_layer = num_layer
      )
    }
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
      
      cond <- torch::torch_cat(
        list(z_rep, W),
        dim = 2
      )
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
#
# In feature-space:
#   X means U, already low-dimensional.
#
# Main use:
#   x_encoder_type = "none"
################################################################################

model_div_f <- torch::nn_module(
  "model_div_f",
  
  initialize = function(x_dim,
                        epsy_dim,
                        epsh_dim,
                        x_emb_dim = 128,
                        x_encoder_type = c("none", "linear", "mlp", "cnn1d"),
                        w_dim = 0,
                        hidden_dim = 100,
                        out_dim,
                        num_layer = 3,
                        use_bn_x = TRUE) {
    
    x_encoder_type <- match.arg(x_encoder_type)
    
    self$x_dim <- as.integer(x_dim)
    self$x_emb_dim <- as.integer(x_emb_dim)
    self$x_encoder_type <- x_encoder_type
    
    self$w_dim <- as.integer(w_dim)
    self$out_dim <- as.integer(out_dim)
    
    self$epsy_dim <- as.integer(epsy_dim)
    self$epsh_dim <- as.integer(epsh_dim)
    self$noise_dim <- as.integer(epsy_dim + epsh_dim)
    
    self$use_w <- w_dim > 0
    
    self$x_encoder <- make_encoder(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type,
      use_bn = use_bn_x,
      input_name = "X in model_div_f"
    )
    
    x_in_dim <- encoder_out_dim(
      input_dim = x_dim,
      emb_dim = x_emb_dim,
      encoder_type = self$x_encoder_type
    )
    
    cond_dim <- x_in_dim + w_dim
    
    self$f_net <- nn_model(
      in_dim = cond_dim,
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
      
      cond <- torch::torch_cat(
        list(x_rep, W),
        dim = 2
      )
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