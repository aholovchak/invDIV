#' Distributional IV Model Function
#'
#' This function fits a distributional IV model to the data. It allows for
#' the tuning of several parameters related to model complexity and model training.
#' Variables are per default internally standardized.
#'
#' @param Z A data frame, matrix, vector, or factor variable representing the instrumental variable.
#' @param X A data frame, matrix, vector, or factor variable representing the predictor.
#' @param Y A data frame, matrix, vector, or factor variable representing the target variable.
#' @param W Optional exogenous variable(s).
#' @param epsx_dim Dimension of the noise corresponding to the predictor.
#' @param epsy_dim Dimension of the noise corresponding to the outcome.
#' @param epsh_dim Dimension of the noise corresponding to the hidden confounder.
#' @param z_emb_dim_g Embedding dimension for Z in g.
#' @param x_emb_dim_f Embedding dimension for X in f.
#' @param z_encoder_type_g Encoder type for Z in g. Use "lookup" for one-hot subject/environment IDs.
#' @param x_encoder_type_f Encoder type for X in f. Use "none" when X is already a learned CNN feature U.
#' @param g_model_type Architecture type for g. Use "mlp" for feature-space DIV.
#' @param use_bn_x Whether to use batch normalization in the X encoder of f.
#' @param hidden_dim Size of hidden layers.
#' @param num_layer Number of layers.
#' @param num_epochs Number of training epochs.
#' @param batch_size Mini-batch size. If NULL or >= n, full-batch training is used.
#' @param batches_per_epoch Number of random mini-batches sampled per epoch. If NULL, one full pass over data is used.
#' @param drop_last Whether to drop the final incomplete mini-batch.
#' @param lr Learning rate.
#' @param beta Beta scaling factor for energy loss.
#' @param silent Whether to suppress output during training.
#' @param standardize Whether to standardize X, Y, and W.
#' @param standardize_Z Whether to standardize Z. For one-hot patient IDs, use FALSE.
#'
#' @return A distributional IV model object with class 'DIV'.
#'
#' @export

div <- function(
    Z, X, Y, W = NULL,
    
    epsx_dim = 50,
    epsy_dim = 50,
    epsh_dim = 50,
    
    z_emb_dim_g = 32,
    x_emb_dim_f = 128,
    
    # New architecture arguments
    z_encoder_type_g = "lookup",
    x_encoder_type_f = "none",
    g_model_type = "mlp",
    use_bn_x = TRUE,
    
    hidden_dim = 100,
    num_layer = 3,
    num_epochs = 1000,
    
    batch_size = 512,
    batches_per_epoch = 1,
    drop_last = TRUE,
    
    lr = 10^(-3),
    beta = 1,
    silent = FALSE,
    
    standardize = TRUE,
    standardize_Z = FALSE) {
  
  # --------------------------------------------------------------------------
  # Check architecture arguments
  # --------------------------------------------------------------------------
  
  z_encoder_type_g <- match.arg(
    z_encoder_type_g,
    choices = c("lookup", "none", "linear", "mlp")
  )
  
  x_encoder_type_f <- match.arg(
    x_encoder_type_f,
    choices = c("none", "linear", "mlp", "cnn1d")
  )
  
  g_model_type <- match.arg(
    g_model_type,
    choices = c("mlp", "cnn1d_decoder")
  )
  
  # --------------------------------------------------------------------------
  # Check input parameters
  # --------------------------------------------------------------------------
  
  assert_logical(standardize)
  assert_logical(standardize_Z)
  assert_logical(use_bn_x)
  
  Z <- check_input(Z)
  X <- check_input(X)
  Y <- check_input(Y)
  
  if (!is.null(W)) {
    W <- check_input(W)
  }
  
  if (dim(Z)[1] != dim(X)[1] || dim(Z)[1] != dim(Y)[1]) {
    stop("Sample size should be same for instrument(s) Z, predictor(s) X and outcome(s) Y.")
  }
  
  if (!is.null(W) && dim(W)[1] != dim(Z)[1]) {
    stop("Sample size of W must match those of Z, X and Y.")
  }
  
  if (dim(Z)[1] <= 1) {
    stop("Sample size should be greater than 1!")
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
  
  muW <- NULL
  sddW <- NULL
  
  if (!is.null(W)) {
    muW <- apply(W, 2, mean)
    sddW <- apply(W, 2, stats::sd)
    
    if (any(sddW <= 0)) {
      warning(
        "Exogenous predictor variable(s) ",
        colnames(W)[which(sddW <= 0)],
        " are constant on training data -- results might be unreliable"
      )
      sddW <- pmax(sddW, 10^(-3))
    }
  }
  
  # --------------------------------------------------------------------------
  # Standardization
  #
  # Important:
  # For one-hot patient ID Z, use standardize_Z = FALSE.
  # For feature-space PPG, X is U = CNN(X_raw), so standardize = TRUE is fine.
  # --------------------------------------------------------------------------
  
  if (standardize) {
    
    if (standardize_Z) {
      Z_train <- sweep(sweep(Z, 2, muZ, FUN = "-"), 2, sddZ, FUN = "/")
    } else {
      Z_train <- Z
    }
    
    X_train <- sweep(sweep(X, 2, muX, FUN = "-"), 2, sddX, FUN = "/")
    Y_train <- sweep(sweep(Y, 2, muY, FUN = "-"), 2, sddY, FUN = "/")
    
    if (!is.null(W)) {
      W_train <- sweep(sweep(W, 2, muW, FUN = "-"), 2, sddW, FUN = "/")
    } else {
      W_train <- NULL
    }
    
  } else {
    
    Z_train <- Z
    X_train <- X
    Y_train <- Y
    W_train <- W
  }
  
  # --------------------------------------------------------------------------
  # Fit DIV model
  # --------------------------------------------------------------------------
  
  DIV_fit <- divfit(
    Z = Z_train,
    X = X_train,
    Y = Y_train,
    W = W_train,
    
    epsx_dim = epsx_dim,
    epsy_dim = epsy_dim,
    epsh_dim = epsh_dim,
    
    z_emb_dim_g = z_emb_dim_g,
    x_emb_dim_f = x_emb_dim_f,
    
    z_encoder_type_g = z_encoder_type_g,
    x_encoder_type_f = x_encoder_type_f,
    g_model_type = g_model_type,
    use_bn_x = use_bn_x,
    
    hidden_dim = hidden_dim,
    num_layer = num_layer,
    num_epochs = num_epochs,
    
    batch_size = batch_size,
    batches_per_epoch = batches_per_epoch,
    drop_last = drop_last,
    
    lr = lr,
    beta = beta,
    silent = silent
  )
  
  # --------------------------------------------------------------------------
  # Helper functions for prediction wrappers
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
  
  standardize_w <- function(w) {
    if (is.null(w)) {
      return(NULL)
    }
    
    w <- check_input(w)
    
    if (standardize) {
      w <- sweep(sweep(w, 2, muW, FUN = "-"), 2, sddW, FUN = "/")
    }
    
    w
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
  
  # --------------------------------------------------------------------------
  # Prediction / sampling wrappers
  # --------------------------------------------------------------------------
  
  DIV_f <- function(x, w = NULL, original_scale = TRUE) {
    # f(X, eps_Y, eps_H, W) -> Y
    #
    # In feature-space PPG:
    #   x is U = E(X_raw), not raw PPG.
    #   x is expected on original U scale.
    #
    # Output is returned on original Y scale by default.
    
    if (!is.null(W_train) && is.null(w)) {
      stop("This DIV model was trained with W, so w must be supplied for prediction.")
    }
    
    x_train_scale <- standardize_x(x)
    w_train_scale <- standardize_w(w)
    
    y_gen <- DIV_fit$DIV_f(
      x = x_train_scale,
      w = w_train_scale
    )
    
    if (original_scale) {
      y_gen <- unstandardize_y(y_gen)
    }
    
    y_gen
  }
  
  DIV_g <- function(z, w = NULL, original_scale = TRUE) {
    # g(Z, eps_X, eps_H, W) -> X
    #
    # In feature-space PPG:
    #   generated X means generated U.
    #
    # z is expected on original scale.
    # For one-hot Z, this is just the one-hot matrix.
    # Output is returned on original X/U scale by default.
    
    if (!is.null(W_train) && is.null(w)) {
      stop("This DIV model was trained with W, so w must be supplied for generation.")
    }
    
    z_train_scale <- standardize_z(z)
    w_train_scale <- standardize_w(w)
    
    x_gen <- DIV_fit$DIV_g(
      z = z_train_scale,
      w = w_train_scale
    )
    
    if (original_scale) {
      x_gen <- unstandardize_x(x_gen)
    }
    
    x_gen
  }
  
  # --------------------------------------------------------------------------
  # Return object
  # --------------------------------------------------------------------------
  
  DIV <- list(
    # Predictive functions
    DIV_f = DIV_f,
    DIV_g = DIV_g,
    
    # Raw fitted functions from divfit, if needed internally
    DIV_f_train_scale = DIV_fit$DIV_f,
    DIV_g_train_scale = DIV_fit$DIV_g,
    
    # Trained model components
    gen_g = DIV_fit$gen_g,
    gen_f = DIV_fit$gen_f,
    
    # Training loss
    loss_vec = DIV_fit$loss_vec,
    
    # Training data and preprocessing
    Z = Z_train,
    X = X_train,
    W = W_train,
    Y = Y_train,
    
    muZ = muZ,
    sddZ = sddZ,
    muX = muX,
    sddX = sddX,
    muW = muW,
    sddW = sddW,
    muY = muY,
    sddY = sddY,
    
    standardize = standardize,
    standardize_Z = standardize_Z,
    
    # Architecture hyperparameters
    epsh_dim = epsh_dim,
    epsx_dim = epsx_dim,
    epsy_dim = epsy_dim,
    
    z_emb_dim_g = z_emb_dim_g,
    x_emb_dim_f = x_emb_dim_f,
    
    z_encoder_type_g = z_encoder_type_g,
    x_encoder_type_f = x_encoder_type_f,
    g_model_type = g_model_type,
    use_bn_x = use_bn_x,
    
    hidden_dim = hidden_dim,
    num_layer = num_layer,
    num_epochs = num_epochs,
    
    batch_size = batch_size,
    batches_per_epoch = batches_per_epoch,
    drop_last = drop_last,
    
    lr = lr,
    beta = beta
  )
  
  class(DIV) <- "DIV"
  
  return(DIV)
}