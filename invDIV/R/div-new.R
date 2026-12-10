#' Fit an invDIV model
#'
#' Fits the invDIV model of Holovchak et al. (Invariant Distributional
#' Prediction under Exogenous Shifts). Stage I fits a generator g for the
#' conditional distribution of X given Z. Stage II fits a representation
#' map h(X, Z, eps_H) and an outcome generator f(X, h, eps_Y) for the
#' conditional distribution of Y given (X, V). By default f has the
#' post-additive form f(x, h, eps_Y) = f1(x) + f2(h, eps_Y) (Assumption M1),
#' and the noise eps_H in h is annealed to zero during training, so that the
#' fitted h is deterministic. These defaults are the settings of the paper.
#'
#' If engression = TRUE, a plain engression baseline is fitted instead.
#'
#' If engression = TRUE:
#'   - Stage I g is skipped
#'   - h is skipped
#'   - only f(X, H_noise, eps_Y) -> Y is trained
#'
#' Encoder behavior:
#'   - encoder_type = "linear" is useful for one-hot/high-dimensional Z.
#'   - encoder_type = "mlp" is useful for high-dimensional continuous inputs.
#'
#' Batching:
#'   - n <= full_batch_n -> full-batch training
#'   - n >  full_batch_n -> mini-batch training
#'
#' @param Z Instrumental variable.
#' @param X Predictor.
#' @param Y Outcome.
#' @param epsx_dim Dimension of noise for X generator.
#' @param epsh_dim Dimension of noise for H generator.
#' @param epsy_dim Dimension of noise for Y generator.
#' @param alpha Fraction of H entries replaced by noise during regularization.
#' @param h_dim Dimension of latent H. If NULL, defaults to min(32, ncol(X)).
#' @param z_emb_dim_g Embedding dimension for Z in g.
#' @param z_emb_dim_h Embedding dimension for Z in h.
#' @param x_emb_dim_h Embedding dimension for X in h.
#' @param x_emb_dim_f Embedding dimension for X in f.
#' @param z_encoder_type_g Encoder type for Z in g: "none", "linear", "mlp".
#' @param z_encoder_type_h Encoder type for Z in h: "none", "linear", "mlp".
#' @param x_encoder_type_h Encoder type for X in h: "none", "linear", "mlp".
#' @param x_encoder_type_f Encoder type for X in f: "none", "linear", "mlp".
#' @param warn_dim_threshold Dimension threshold below which no encoder is used in "auto" mode.
#' @param hidden_dim Size of hidden layers.
#' @param num_layer Number of layers.
#' @param num_epochs Number of epochs.
#' @param batch_size Mini-batch size.
#' @param batches_per_epoch Number of random mini-batches sampled per epoch.
#' @param drop_last Whether to drop incomplete mini-batches.
#' @param full_batch_n If n <= full_batch_n, full-batch training is used.
#' @param lr Learning rate.
#' @param beta Beta scaling factor for energy loss.
#' @param silent Whether to suppress training output.
#' @param standardize Whether to standardize X and Y.
#' @param standardize_Z Whether to standardize Z. For one-hot patient IDs, use FALSE.
#' @param generator Form of the outcome generator f: "post_additive"
#'   (default, f1(x) + f2(h, eps_Y)) or "unrestricted" (one network of
#'   (x, h, eps_Y)).
#' @param h_noise_anneal Fraction of the training epochs after which the
#'   scale of eps_H in h reaches 0. The scale decreases linearly from 1 and
#'   stays 0 afterwards. Default 0.5. NULL: no annealing (eps_H keeps scale 1).
#' @param engression If TRUE, train only the f model as engression baseline.
#' @param device Torch device.
#'
#' @return A distributional IV model object with class 'invDIV'.
#'
#' @examples
#' \donttest{
#' # Exogenous Z, hidden U affecting both X and Y
#' set.seed(1)
#' n <- 1000
#' Z <- rnorm(n); U <- rnorm(n)
#' X <- Z + U
#' Y <- tanh(X) + U + rnorm(n)
#' fit <- invdiv(Z = Z, X = X, Y = Y, epsx_dim = 10, epsh_dim = 10, epsy_dim = 10,
#'               alpha = 0.01, num_epochs = 500, silent = TRUE)
#' xg <- matrix(seq(-2, 2, length.out = 5))
#' predict(fit, Xtest = xg, type = "mean")
#' predict(fit, Xtest = xg, type = "quantile", quantiles = c(0.1, 0.5, 0.9))
#' }
#'
#' @export

invdiv <- function(
    Z, X, Y,
    
    epsx_dim = 50,
    epsh_dim = 50,
    epsy_dim = 50,
    alpha = 0.1,
    
    h_dim = NULL,
    z_emb_dim_g = 32,
    z_emb_dim_h = 32,
    x_emb_dim_h = 128,
    x_emb_dim_f = 128,
    
    z_encoder_type_g = "none",
    z_encoder_type_h = "none",
    x_encoder_type_h = "none",
    x_encoder_type_f = "none",
    warn_dim_threshold = 3,
    
    hidden_dim = 100,
    num_layer = 3,
    num_epochs = 1000,
    
    batch_size = 512,
    batches_per_epoch = 1,
    drop_last = TRUE,
    full_batch_n = 10000,
    
    lr = 10^(-3),
    beta = 1,
    silent = FALSE,
    
    standardize = TRUE,
    standardize_Z = TRUE,
    
    generator = c("post_additive", "unrestricted"),
    h_noise_anneal = 0.5,
    
    engression = FALSE,
    
    device = device,
    ...) {
  
  generator <- match.arg(generator)
  if (!is.null(h_noise_anneal)) {
    assert_number(h_noise_anneal, lower = 1e-8, upper = 1)
  }
  
  device <- use_device()
  print(paste("Using device:", device))
  
  # --------------------------------------------------------------------------
  # Check input parameters
  # --------------------------------------------------------------------------
  assert_logical(standardize)
  assert_logical(standardize_Z)
  assert_logical(engression)
  
  encoder_choices <- c("none", "linear", "mlp", "lookup")
  
  z_encoder_type_g <- match.arg(z_encoder_type_g, choices = encoder_choices)
  z_encoder_type_h <- match.arg(z_encoder_type_h, choices = encoder_choices)
  x_encoder_type_h <- match.arg(x_encoder_type_h, choices = encoder_choices)
  x_encoder_type_f <- match.arg(x_encoder_type_f, choices = encoder_choices)
  
  Z <- check_input(Z)
  X <- check_input(X)
  Y <- check_input(Y)
  
  if (dim(Z)[1] != dim(X)[1] || dim(Z)[1] != dim(Y)[1]) {
    stop("Sample size should be same for instrument(s) Z, predictor(s) X and outcome(s) Y.")
  }
  
  if (dim(Z)[1] <= 1) {
    stop("Sample size should be greater than 1!")
  }
  
  if (is.null(h_dim)) {
    h_dim <- min(32, ncol(X))
  }
  
  # --------------------------------------------------------------------------
  # Store preprocessing statistics
  # --------------------------------------------------------------------------
  muZ <- apply(Z, 2, mean)
  sddZ <- apply(Z, 2, stats::sd)
  
  if (any(sddZ <= 0)) {
    warning(
      "instrument variable(s) ",
      colnames(Z)[which(sddZ <= 0)],
      " are constant on training data -- results might be unreliable"
    )
    sddZ <- pmax(sddZ, 10^(-3))
  }
  
  muX <- apply(X, 2, mean)
  sddX <- apply(X, 2, stats::sd)
  
  if (any(sddX <= 0)) {
    warning(
      "predictor variable(s) ",
      colnames(X)[which(sddX <= 0)],
      " are constant on training data -- results might be unreliable"
    )
    sddX <- pmax(sddX, 10^(-3))
  }
  
  muY <- apply(Y, 2, mean)
  sddY <- apply(Y, 2, stats::sd)
  
  if (any(sddY <= 0)) {
    warning(
      "outcome variable(s) ",
      colnames(Y)[which(sddY <= 0)],
      " are constant on training data -- results might be unreliable"
    )
    sddY <- pmax(sddY, 10^(-3))
  }
  
  # --------------------------------------------------------------------------
  # Standardization
  # --------------------------------------------------------------------------
  if (standardize) {
    
    if (standardize_Z) {
      Z_train <- sweep(sweep(Z, 2, muZ, FUN = "-"), 2, sddZ, FUN = "/")
    } else {
      Z_train <- Z
    }
    
    X_train <- sweep(sweep(X, 2, muX, FUN = "-"), 2, sddX, FUN = "/")
    Y_train <- sweep(sweep(Y, 2, muY, FUN = "-"), 2, sddY, FUN = "/")
    
  } else {
    
    Z_train <- Z
    X_train <- X
    Y_train <- Y
  }
  
  # --------------------------------------------------------------------------
  # Fit model
  # --------------------------------------------------------------------------
  invDIV_fit <- invdivfit(
    Z = Z_train,
    X = X_train,
    Y = Y_train,
    
    epsx_dim = epsx_dim,
    epsh_dim = epsh_dim,
    epsy_dim = epsy_dim,
    alpha = alpha,
    
    h_dim = h_dim,
    z_emb_dim_g = z_emb_dim_g,
    z_emb_dim_h = z_emb_dim_h,
    x_emb_dim_h = x_emb_dim_h,
    x_emb_dim_f = x_emb_dim_f,
    
    z_encoder_type_g = z_encoder_type_g,
    z_encoder_type_h = z_encoder_type_h,
    x_encoder_type_h = x_encoder_type_h,
    x_encoder_type_f = x_encoder_type_f,
    warn_dim_threshold = warn_dim_threshold,
    
    hidden_dim = hidden_dim,
    num_layer = num_layer,
    num_epochs = num_epochs,
    
    batch_size = batch_size,
    batches_per_epoch = batches_per_epoch,
    drop_last = drop_last,
    full_batch_n = full_batch_n,
    
    lr = lr,
    beta = beta,
    silent = silent,
    device = device,
    
    generator = generator,
    h_noise_anneal = h_noise_anneal,
    
    engression = engression,
    
    ...
  )
  
  # --------------------------------------------------------------------------
  # Helper functions
  # --------------------------------------------------------------------------
  standardize_x <- function(x) {
    x <- check_input(x)
    
    if (standardize) {
      x <- sweep(sweep(x, 2, muX, FUN = "-"), 2, sddX, FUN = "/")
    }
    
    x
  }
  
  standardize_z <- function(z) {
    z <- check_input(z)
    
    if (standardize && standardize_Z) {
      z <- sweep(sweep(z, 2, muZ, FUN = "-"), 2, sddZ, FUN = "/")
    }
    
    z
  }
  
  unstandardize_x <- function(x) {
    if (standardize) {
      x <- sweep(sweep(x, 2, sddX, FUN = "*"), 2, muX, FUN = "+")
    }
    
    x
  }
  
  unstandardize_y <- function(y) {
    if (standardize) {
      y <- sweep(sweep(y, 2, sddY, FUN = "*"), 2, muY, FUN = "+")
    }
    
    y
  }
  
  tensor_to_matrix <- function(tensor, ncol_out) {
    arr <- as_array(tensor$to(device = torch_device("cpu")))
    matrix(arr, ncol = ncol_out)
  }
  
  # --------------------------------------------------------------------------
  # Prediction / sampling wrappers
  # --------------------------------------------------------------------------
  
  DIV_g <- function(z, original_scale = TRUE) {
    # g(Z, eps_X) -> X
    #
    # Not available for engression = TRUE.
    
    if (is.null(invDIV_fit$gen_g)) {
      stop("DIV_g is not available when engression = TRUE.")
    }
    
    invDIV_fit$gen_g$eval()
    
    z <- standardize_z(z)
    
    out_dim_X <- invDIV_fit$gen_g$out_dim
    
    z_tensor <- torch_tensor(
      z,
      dtype = torch_float(),
      device = device
    )
    
    noise_x <- torch_randn(
      nrow(z),
      invDIV_fit$gen_g$noise_dim,
      device = device
    )
    
    X_gen <- invDIV_fit$gen_g(z_tensor, noise_x)
    X_gen <- tensor_to_matrix(X_gen, out_dim_X)
    
    if (original_scale) {
      X_gen <- unstandardize_x(X_gen)
    }
    
    X_gen
  }
  
  
  DIV_h <- function(x, z) {
    # h(X, Z, eps_H) -> H
    #
    # Not available for engression = TRUE.
    
    if (is.null(invDIV_fit$gen_h)) {
      stop("DIV_h is not available when engression = TRUE.")
    }
    
    invDIV_fit$gen_h$eval()
    
    x <- standardize_x(x)
    z <- standardize_z(z)
    
    out_dim_H <- invDIV_fit$gen_h$out_dim
    
    x_tensor <- torch_tensor(
      x,
      dtype = torch_float(),
      device = device
    )
    
    z_tensor <- torch_tensor(
      z,
      dtype = torch_float(),
      device = device
    )
    
    eps_h <- torch_randn(
      nrow(x),
      invDIV_fit$gen_h$noise_dim,
      device = device
    )
    
    H_gen <- invDIV_fit$gen_h(x_tensor, z_tensor, eps_h)
    H_gen <- tensor_to_matrix(H_gen, out_dim_H)
    
    H_gen
  }
  
  
  DIV_f <- function(x, original_scale = TRUE) {
    # f(X, H, eps_Y) -> Y
    #
    # For invDIV:
    #   H dimension is invDIV_fit$gen_h$out_dim.
    #
    # For engression:
    #   gen_h is NULL, so H is sampled as N(0, I_h_dim).
    
    invDIV_fit$gen_f$eval()
    
    x <- standardize_x(x)
    
    out_dim_Y <- invDIV_fit$gen_f$out_dim
    
    out_dim_H <- if (!is.null(invDIV_fit$gen_h)) {
      invDIV_fit$gen_h$out_dim
    } else {
      h_dim
    }
    
    x_tensor <- torch_tensor(
      x,
      dtype = torch_float(),
      device = device
    )
    
    H_noise <- torch_randn(
      nrow(x),
      out_dim_H,
      device = device
    )
    
    noise_y <- torch_randn(
      nrow(x),
      invDIV_fit$gen_f$noise_dim,
      device = device
    )
    
    Y_gen <- invDIV_fit$gen_f(x_tensor, H_noise, noise_y)
    Y_gen <- tensor_to_matrix(Y_gen, out_dim_Y)
    
    if (original_scale) {
      Y_gen <- unstandardize_y(Y_gen)
    }
    
    Y_gen
  }
  
  # --------------------------------------------------------------------------
  # Return object
  # --------------------------------------------------------------------------
  invDIV <- list(
    # Predictive functions
    DIV_g = DIV_g,
    DIV_h = DIV_h,
    DIV_f = DIV_f,
    
    # Trained model components
    gen_g = invDIV_fit$gen_g,
    gen_h = invDIV_fit$gen_h,
    gen_f = invDIV_fit$gen_f,
    
    # Training losses
    loss_vec_g = invDIV_fit$loss_vec_g,
    loss_vec_hf = invDIV_fit$loss_vec_hf,
    loss_vec_f = invDIV_fit$loss_vec_f,
    loss_vec_h = invDIV_fit$loss_vec_h,
    
    # Training data and preprocessing
    Z = Z_train,
    X = X_train,
    Y = Y_train,
    
    muZ = muZ,
    sddZ = sddZ,
    muX = muX,
    sddX = sddX,
    muY = muY,
    sddY = sddY,
    
    standardize = standardize,
    standardize_Z = standardize_Z,
    
    # Architecture hyperparameters
    epsx_dim = epsx_dim,
    epsh_dim = epsh_dim,
    epsy_dim = epsy_dim,
    alpha = alpha,
    
    h_dim = h_dim,
    z_emb_dim_g = z_emb_dim_g,
    z_emb_dim_h = z_emb_dim_h,
    x_emb_dim_h = x_emb_dim_h,
    x_emb_dim_f = x_emb_dim_f,
    
    z_encoder_type_g = z_encoder_type_g,
    z_encoder_type_h = z_encoder_type_h,
    x_encoder_type_h = x_encoder_type_h,
    x_encoder_type_f = x_encoder_type_f,
    warn_dim_threshold = warn_dim_threshold,
    
    hidden_dim = hidden_dim,
    num_layer = num_layer,
    num_epochs = num_epochs,
    
    batch_size = batch_size,
    batches_per_epoch = batches_per_epoch,
    drop_last = drop_last,
    full_batch_n = full_batch_n,
    
    lr = lr,
    beta = beta,
    device = device,
    
    generator = generator,
    h_noise_anneal = h_noise_anneal,
    
    engression = engression
  )
  
  class(invDIV) <- "invDIV"
  
  return(invDIV)
}