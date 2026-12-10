#' Convert Data Frame to Numeric Matrix
#'
#' This function converts a data frame into a numeric matrix. If the data frame
#' contains factor variables, they are first converted to dummys. If the data frame
#' contains character variables, they are first converted to numeric.
#'
#' @param df A data frame to be converted to a numeric matrix.
#'
#' @return A numeric matrix corresponding to the input data frame.
#'
#' @keywords internal
#' @importFrom stats model.matrix

dftomat <- function(df) {
  for (col_name in names(df)) {
    if (is.character(df[[col_name]])) {
      # Character variable(s) converted to factor variables
      df[[col_name]] <- as.factor(df[[col_name]])
      # If too many factor levels, maybe variable is not a factor variable -> check manually
      if(length(levels(df[[col_name]])) > 0.1 * length(df[,1])){
        stop(paste(col_name, "constist of too many factor levels, check if variable type correct."))
      } }
    if (is.factor(df[[col_name]])) {
      # Create dummy variables for the factor column
      dummy_vars <- stats::model.matrix(~ . - 1, data = data.frame(df[[col_name]]))
      # Clean and add the dummy variables to the data frame
      cleaned_colnames <- make.names(paste(col_name, levels(df[[col_name]]), sep = "_"), unique = TRUE)
      colnames(dummy_vars) <- cleaned_colnames
      df <- df[, -which(names(df) == col_name)]
      df <- cbind(df, dummy_vars)
    } else {
      # Leave non-factor and non-character variables as numeric
      df[[col_name]] <- as.numeric(df[[col_name]])
    }
  }

  # Convert the data frame to a matrix
  df <- as.matrix(df)
  return(df)
}
