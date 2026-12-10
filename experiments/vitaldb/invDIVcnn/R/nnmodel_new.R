#' Define Neural Network Architectures for invDIV
#'
#' This file contains:
#'   1) generic MLP generator/head
#'   2) 1D-CNN encoder for raw PPG segments
#'   3) conditional 1D-CNN decoder for generating raw PPG segments
#'   4) model_g, model_h, model_f
#'
#' Main raw-PPG architecture:
#'
#'   g: Z, eps_X -> 1D-CNN decoder -> X_hat
#'   h: CNN(X), Z, eps_H -> MLP -> H_hat
#'   f: CNN(X), H_hat, eps_Y -> MLP -> Y_hat
#'
#' For low-dimensional simulations and embeddings, keep:
#'
#'   g_model_type = "mlp"
#'   x_encoder_type_h = "none" / "mlp" / "linear"
#'   x_encoder_type_f = "none" / "mlp" / "linear"


################################################################################
# Base MLP architecture
################################################################################

nn_model <- function(in_dim,
                     noise_dim,
                     hidden_dim = 100,
                     out_dim,
                     num_layer = 3) {
  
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
  
  gen_model
}


################################################################################
# 1D-CNN encoder for raw PPG segments
#
# Input:
#   X: [batch, L] or [batch, 1, L]
#
# Output:
#   embedding: [batch, emb_dim]
################################################################################

make_ppg_cnn_encoder <- function(input_len,
                                 emb_dim = 128,
                                 in_channels = 1,
                                 base_channels = 32,
                                 use_bn = TRUE) {
  
  nn_module(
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
      
      self$conv1 <- nn_conv1d(
        in_channels = self$in_channels,
        out_channels = c1,
        kernel_size = 15,
        stride = 2,
        padding = 7
      )
      
      self$conv2 <- nn_conv1d(
        in_channels = c1,
        out_channels = c2,
        kernel_size = 9,
        stride = 2,
        padding = 4
      )
      
      self$conv3 <- nn_conv1d(
        in_channels = c2,
        out_channels = c3,
        kernel_size = 7,
        stride = 2,
        padding = 3
      )
      
      self$conv4 <- nn_conv1d(
        in_channels = c3,
        out_channels = c3,
        kernel_size = 5,
        stride = 1,
        padding = 2
      )
      
      if (self$use_bn) {
        self$bn1 <- nn_batch_norm1d(c1)
        self$bn2 <- nn_batch_norm1d(c2)
        self$bn3 <- nn_batch_norm1d(c3)
        self$bn4 <- nn_batch_norm1d(c3)
      }
      
      self$pool <- nn_adaptive_avg_pool1d(output_size = 1)
      
      if (self$use_bn) {
        self$head <- nn_sequential(
          nn_linear(c3, self$emb_dim),
          nn_elu(),
          nn_batch_norm1d(self$emb_dim)
        )
      } else {
        self$head <- nn_sequential(
          nn_linear(c3, self$emb_dim),
          nn_elu()
        )
      }
    },
    
    forward = function(x) {
      # [batch, L] -> [batch, 1, L]
      if (x$dim() == 2) {
        x <- x$unsqueeze(2)
      }
      
      x <- self$conv1(x)
      if (self$use_bn) x <- self$bn1(x)
      x <- nnf_elu(x)
      
      x <- self$conv2(x)
      if (self$use_bn) x <- self$bn2(x)
      x <- nnf_elu(x)
      
      x <- self$conv3(x)
      if (self$use_bn) x <- self$bn3(x)
      x <- nnf_elu(x)
      
      x <- self$conv4(x)
      if (self$use_bn) x <- self$bn4(x)
      x <- nnf_elu(x)
      
      x <- self$pool(x)     # [batch, channels, 1]
      x <- x$squeeze(3)     # [batch, channels]
      
      self$head(x)          # [batch, emb_dim]
    }
  )()
}


################################################################################
# Conditional 1D-CNN decoder for raw PPG generation
#
# Used in:
#   g(Z, eps_X) -> X_hat
#
# Input:
#   conditioning + noise: [batch, in_dim + noise_dim]
#
# Output:
#   generated PPG segment: [batch, out_dim]
#
# Notes:
#   - For out_dim = 1024, latent_len = 64 and output length = 1024.
#   - For out_dim = 1250, latent_len = 79 and output length = 1264,
#     then cropped to 1250.
################################################################################

nn_model_ppg_decoder <- function(in_dim,
                                 noise_dim,
                                 hidden_dim = 64,
                                 out_dim,
                                 num_layer = 3) {
  
  nn_module(
    "PPGCNNDecoder",
    
    initialize = function() {
      
      self$in_dim <- as.integer(in_dim)
      self$noise_dim <- as.integer(noise_dim)
      self$hidden_dim <- as.integer(hidden_dim)
      self$out_dim <- as.integer(out_dim)
      self$num_layer <- as.integer(num_layer)
      
      self$input_dim <- self$in_dim + self$noise_dim
      
      # Four stride-2 upsampling blocks.
      # generated length = latent_len * 16.
      self$latent_len <- as.integer(ceiling(self$out_dim / 16))
      self$start_channels <- as.integer(4 * self$hidden_dim)
      
      self$project <- nn_sequential(
        nn_linear(
          self$input_dim,
          self$start_channels * self$latent_len
        ),
        nn_elu()
      )
      
      self$deconv1 <- nn_sequential(
        nn_conv_transpose1d(
          in_channels = self$start_channels,
          out_channels = 2 * self$hidden_dim,
          kernel_size = 4,
          stride = 2,
          padding = 1
        ),
        nn_batch_norm1d(2 * self$hidden_dim),
        nn_elu()
      )
      
      self$deconv2 <- nn_sequential(
        nn_conv_transpose1d(
          in_channels = 2 * self$hidden_dim,
          out_channels = self$hidden_dim,
          kernel_size = 4,
          stride = 2,
          padding = 1
        ),
        nn_batch_norm1d(self$hidden_dim),
        nn_elu()
      )
      
      self$deconv3 <- nn_sequential(
        nn_conv_transpose1d(
          in_channels = self$hidden_dim,
          out_channels = self$hidden_dim,
          kernel_size = 4,
          stride = 2,
          padding = 1
        ),
        nn_batch_norm1d(self$hidden_dim),
        nn_elu()
      )
      
      self$deconv4 <- nn_sequential(
        nn_conv_transpose1d(
          in_channels = self$hidden_dim,
          out_channels = self$hidden_dim,
          kernel_size = 4,
          stride = 2,
          padding = 1
        ),
        nn_batch_norm1d(self$hidden_dim),
        nn_elu()
      )
      
      self$out_conv <- nn_conv1d(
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
      
      # Crop if generated length is larger than requested out_dim.
      if (y$size(3) > self$out_dim) {
        y <- y$narrow(3, 1, self$out_dim)
      }
      
      y$view(c(batch_size, self$out_dim))
    }
  )()
}


################################################################################
# Encoder helpers
################################################################################

resolve_encoder_type <- function(input_dim,
                                 encoder_type = c(
                                   "none",
                                   "linear",
                                   "mlp",
                                   "lookup",
                                   "cnn1d"
                                 ),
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
      "Consider encoder_type = 'cnn1d' for raw 1D signals, ",
      "'lookup' for one-hot/categorical inputs, ",
      "'linear' for continuous linear compression, or ",
      "'mlp' for nonlinear continuous encoding.",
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
                         encoder_type = c(
                           "none",
                           "linear",
                           "mlp",
                           "lookup",
                           "cnn1d"
                         ),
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
                        num_layer = 3,
                        g_model_type = c("mlp", "cnn1d_decoder")) {
    
    g_model_type <- match.arg(g_model_type)
    
    self$z_dim <- as.integer(z_dim)
    self$z_emb_dim <- as.integer(z_emb_dim)
    self$noise_dim <- as.integer(epsx_dim)
    self$out_dim <- as.integer(out_dim)
    self$g_model_type <- g_model_type
    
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
    
    if (self$g_model_type == "cnn1d_decoder") {
      self$g_net <- nn_model_ppg_decoder(
        in_dim = z_in_dim,
        noise_dim = epsx_dim,
        hidden_dim = hidden_dim,
        out_dim = out_dim,
        num_layer = num_layer
      )
    } else {
      self$g_net <- nn_model(
        in_dim = z_in_dim,
        noise_dim = epsx_dim,
        hidden_dim = hidden_dim,
        out_dim = out_dim,
        num_layer = num_layer
      )
    }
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
  },
  
  forward = function(X_input, Z, eps_h) {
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